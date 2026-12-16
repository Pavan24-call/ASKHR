"""Hybrid retriever: BM25 (lexical) + FAISS (semantic) fused with weighted Reciprocal Rank Fusion."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from rank_bm25 import BM25Okapi

from .text_utils import expand_query, tokenize

MODES = ("hybrid", "bm25", "dense")


class NormalizedEmbeddings(Embeddings):
    """L2-normalises any embedding model so FAISS inner product == cosine similarity."""

    def __init__(self, base: Embeddings):
        self.base = base

    @staticmethod
    def _norm(vec: list[float]) -> list[float]:
        arr = np.asarray(vec, dtype="float32")
        n = float(np.linalg.norm(arr))
        return (arr / n if n > 0 else arr).tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._norm(v) for v in self.base.embed_documents(texts)]

    def embed_query(self, text: str) -> list[float]:
        return self._norm(self.base.embed_query(text))


@dataclass
class Hit:
    doc: Document
    score: float  # fused (hybrid) or native score of the single retriever used
    bm25_score: float | None = None
    dense_score: float | None = None
    bm25_rank: int | None = None
    dense_rank: int | None = None


class HybridRetriever:
    def __init__(
        self,
        chunks: list[Document],
        embeddings: Embeddings,
        mode: str = "hybrid",
        top_k: int = 4,
        bm25_weight: float = 0.5,
        rrf_k: int = 60,
        fetch_multiplier: int = 4,
        vectorstore: FAISS | None = None,
    ):
        if not chunks:
            raise ValueError("Cannot build a retriever from zero chunks")
        self.chunks = chunks
        self.embeddings = embeddings if isinstance(embeddings, NormalizedEmbeddings) else NormalizedEmbeddings(embeddings)
        self.mode = mode
        self.top_k = top_k
        self.bm25_weight = bm25_weight
        self.rrf_k = rrf_k
        self.fetch_multiplier = fetch_multiplier
        self._by_id = {c.metadata["chunk_id"]: c for c in chunks}
        self.bm25 = BM25Okapi([tokenize(c.page_content) or ["_empty_"] for c in chunks])
        self.vectorstore = vectorstore or FAISS.from_documents(
            chunks,
            self.embeddings,
            distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT,  # cosine: vectors are L2-normalised
        )

    # ------------------------------------------------------------------ search
    def _bm25_search(self, query: str, k: int) -> list[tuple[Document, float]]:
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = self.bm25.get_scores(tokens)
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [(self.chunks[i], float(scores[i])) for i in order if scores[i] > 0]

    def _dense_search(self, query: str, k: int) -> list[tuple[Document, float]]:
        return [(d, float(s)) for d, s in self.vectorstore.similarity_search_with_score(query, k=k)]

    def search(self, query: str, top_k: int | None = None, mode: str | None = None) -> list[Hit]:
        k = top_k or self.top_k
        mode = mode or self.mode
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        query = expand_query(query)
        fetch = min(len(self.chunks), max(k, k * self.fetch_multiplier))

        if mode == "bm25":
            return [
                Hit(d, s, bm25_score=s, bm25_rank=r)
                for r, (d, s) in enumerate(self._bm25_search(query, k), 1)
            ]
        if mode == "dense":
            return [
                Hit(d, s, dense_score=s, dense_rank=r)
                for r, (d, s) in enumerate(self._dense_search(query, k), 1)
            ]

        bm25 = self._bm25_search(query, fetch)
        dense = self._dense_search(query, fetch)
        fused: dict[str, Hit] = {}
        w_b, w_d = self.bm25_weight, 1.0 - self.bm25_weight
        for rank, (doc, score) in enumerate(bm25, 1):
            cid = doc.metadata["chunk_id"]
            hit = fused.setdefault(cid, Hit(doc, 0.0))
            hit.score += w_b / (self.rrf_k + rank)
            hit.bm25_score, hit.bm25_rank = score, rank
        for rank, (doc, score) in enumerate(dense, 1):
            cid = doc.metadata["chunk_id"]
            hit = fused.setdefault(cid, Hit(doc, 0.0))
            hit.score += w_d / (self.rrf_k + rank)
            hit.dense_score, hit.dense_rank = score, rank
        return sorted(fused.values(), key=lambda h: h.score, reverse=True)[:k]

    def as_langchain_retriever(self, **kwargs: Any) -> BaseRetriever:
        """Expose this retriever as a standard LangChain ``BaseRetriever`` (for LCEL chains)."""
        return _LangChainAdapter(hybrid=self, **kwargs)

    # ------------------------------------------------------------- persistence
    def save(self, directory: str | Path, meta: dict | None = None) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.vectorstore.save_local(str(directory / "faiss"))
        payload = [{"text": c.page_content, "metadata": c.metadata} for c in self.chunks]
        (directory / "chunks.json").write_text(json.dumps(payload, ensure_ascii=False))
        (directory / "meta.json").write_text(json.dumps(meta or {}, indent=2, sort_keys=True))

    @classmethod
    def load(cls, directory: str | Path, embeddings: Embeddings, **kwargs: Any) -> "HybridRetriever":
        directory = Path(directory)
        payload = json.loads((directory / "chunks.json").read_text())
        chunks = [Document(page_content=p["text"], metadata=p["metadata"]) for p in payload]
        # The FAISS pickle is our own, locally written artefact - safe to deserialise.
        vs = FAISS.load_local(
            str(directory / "faiss"), NormalizedEmbeddings(embeddings), allow_dangerous_deserialization=True,
            distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT,
        )
        return cls(chunks, embeddings, vectorstore=vs, **kwargs)


class _LangChainAdapter(BaseRetriever):
    hybrid: Any
    top_k: int = 4

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        out = []
        for h in self.hybrid.search(query, top_k=self.top_k):
            meta = dict(h.doc.metadata, score=h.score)
            out.append(Document(page_content=h.doc.page_content, metadata=meta))
        return out
