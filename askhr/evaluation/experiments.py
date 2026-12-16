"""Grid search over chunking strategy, chunk size, embedding model, retriever and top-k.

    python -m askhr experiments --embeddings hashing,hashing-word,hashing-char
    python -m askhr experiments --embeddings gemini,huggingface:sentence-transformers/all-MiniLM-L6-v2
"""
from __future__ import annotations

import itertools
from pathlib import Path

import pandas as pd

from ..chunking import split_documents
from ..embeddings import get_embeddings
from ..loader import load_policies
from ..retriever import HybridRetriever
from ..settings import Settings
from .dataset import load_golden
from .retrieval_metrics import evaluate_retrieval


def parse_embedding(spec: str) -> tuple[str, str]:
    provider, _, model = spec.partition(":")
    return provider, model


def run_grid(
    settings: Settings,
    embeddings: list[str],
    strategies=("fixed", "recursive"),
    chunk_sizes=(300, 600, 1000),
    top_ks=(1, 3, 5),
    modes=("bm25", "dense", "hybrid"),
    overlap_ratio: float = 0.15,
    golden: list[dict] | None = None,
    progress=print,
) -> pd.DataFrame:
    golden = golden or load_golden()
    docs = load_policies(settings.policy_dir)
    rows = []
    for spec in embeddings:
        provider, model = parse_embedding(spec)
        try:
            emb = get_embeddings(provider, model)
        except Exception as exc:
            progress(f"! skipping embedding {spec!r}: {exc}")
            continue
        for strategy, size in itertools.product(strategies, chunk_sizes):
            chunks = split_documents(docs, strategy, size, int(size * overlap_ratio))
            retriever = HybridRetriever(chunks, emb, bm25_weight=settings.bm25_weight)
            for mode, k, qtype in itertools.product(modes, top_ks, ("natural", "exact")):
                subset = [g for g in golden if g.get("type", "natural") == qtype]
                sc = evaluate_retrieval(retriever, subset, k, mode).as_dict()
                rows.append(
                    {"embedding": spec, "chunking": strategy, "chunk_size": size, "n_chunks": len(chunks),
                     "retriever": mode, "top_k": k, "qtype": qtype, **sc}
                )
            progress(f"  done {spec} / {strategy} / {size}")
    df = pd.DataFrame(rows)
    return df


def summarize(df: pd.DataFrame) -> str:
    if df.empty:
        return "No results."
    lines = []
    agg = df.groupby(["embedding", "chunking", "chunk_size", "retriever", "top_k"])[["hit_rate", "mrr", "context_precision"]].mean().reset_index()
    best = agg.sort_values(["hit_rate", "mrr", "context_precision"], ascending=False).iloc[0]
    lines.append(f"Best overall: {best.embedding} | {best.chunking} {best.chunk_size} | {best.retriever} | k={best.top_k}"
                 f"  -> hit@k={best.hit_rate:.3f} MRR={best.mrr:.3f} ctx-precision={best.context_precision:.3f}")
    metrics = ["hit_rate", "mrr", "context_precision"]
    for col in ("retriever", "chunking", "embedding", "chunk_size", "top_k"):
        g = df.groupby([col, "qtype"])[metrics].mean().round(3).unstack("qtype")
        lines.append(f"\nMean by {col} (natural vs exact-term questions):\n{g.to_string()}")
    return "\n".join(lines)


def save(df: pd.DataFrame, out_dir: str | Path) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "retrieval_experiments.csv"
    df.to_csv(path, index=False)
    return path
