"""RAGAS evaluation: faithfulness, answer (response) relevancy and context precision.

Needs a Gemini API key (RAGAS uses an LLM judge). Without a key use ``--dry-run`` to build and
save the RAGAS dataset only.

    python -m askhr ragas --prompt v1      # baseline prompt
    python -m askhr ragas --prompt v2      # tuned prompt
"""
from __future__ import annotations

import warnings
from pathlib import Path

import pandas as pd

from ..rag import AskHR
from ..settings import Settings
from .dataset import load_golden

warnings.filterwarnings("ignore")


def build_samples(app: AskHR, golden: list[dict], limit: int | None = None) -> list[dict]:
    samples = []
    for item in golden[:limit]:
        r = app.ask(item["question"])
        samples.append(
            {
                "user_input": item["question"],
                "retrieved_contexts": r.contexts,
                "response": r.answer,
                "reference": item["reference"],
            }
        )
    return samples


def run_ragas(settings: Settings, limit: int | None = None, dry_run: bool = False, out_dir: str | Path = "eval/results") -> pd.DataFrame:
    app = AskHR.from_settings(settings)
    samples = build_samples(app, load_golden(), limit)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{settings.prompt_version}_{settings.chunk_strategy}{settings.chunk_size}_k{settings.top_k}_{settings.retrieval_mode}"

    if dry_run:
        df = pd.DataFrame(samples)
        df.to_csv(out_dir / f"ragas_dataset_{tag}.csv", index=False)
        return df

    from ragas import EvaluationDataset, evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import Faithfulness, LLMContextPrecisionWithoutReference, ResponseRelevancy

    from ..embeddings import get_embeddings
    from ..llm import get_chat_model

    # The judge always uses Gemini (and Gemini embeddings for answer relevancy).
    llm = LangchainLLMWrapper(get_chat_model(settings))
    emb = LangchainEmbeddingsWrapper(get_embeddings("gemini"))
    result = evaluate(
        EvaluationDataset.from_list(samples),
        metrics=[Faithfulness(), ResponseRelevancy(), LLMContextPrecisionWithoutReference()],
        llm=llm,
        embeddings=emb,
    )
    df = result.to_pandas()
    df.to_csv(out_dir / f"ragas_scores_{tag}.csv", index=False)
    return df


def summarize(df: pd.DataFrame) -> str:
    cols = [c for c in ("faithfulness", "answer_relevancy", "llm_context_precision_without_reference") if c in df]
    return df[cols].mean().round(3).to_string() if cols else df.head().to_string()
