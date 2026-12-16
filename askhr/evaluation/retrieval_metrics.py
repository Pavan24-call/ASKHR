"""Label-based retrieval metrics (no LLM needed).

A retrieved chunk is *relevant* for a golden question when it comes from the expected policy file
AND contains the evidence phrase. Chunking that splits the evidence across two chunks therefore
(correctly) scores worse.
"""
from __future__ import annotations

from dataclasses import dataclass

from ..retriever import HybridRetriever
from ..text_utils import normalize_ws


def is_relevant(doc, item: dict) -> bool:
    return doc.metadata["source"] == item["source"] and normalize_ws(item["evidence"]) in normalize_ws(doc.page_content)


@dataclass
class RetrievalScores:
    hit_rate: float  # fraction of questions with >=1 relevant chunk in top-k
    mrr: float  # mean reciprocal rank of the first relevant chunk
    context_precision: float  # mean fraction of retrieved chunks that are relevant
    avg_chunk_chars: float
    n: int

    def as_dict(self) -> dict:
        return {k: round(v, 4) if isinstance(v, float) else v for k, v in self.__dict__.items()}


def evaluate_retrieval(retriever: HybridRetriever, golden: list[dict], top_k: int, mode: str) -> RetrievalScores:
    hits_ok = rr_sum = prec_sum = chars = 0.0
    n_chunks = 0
    for item in golden:
        hits = retriever.search(item["question"], top_k=top_k, mode=mode)
        flags = [is_relevant(h.doc, item) for h in hits]
        if any(flags):
            hits_ok += 1
            rr_sum += 1.0 / (flags.index(True) + 1)
        prec_sum += (sum(flags) / len(flags)) if flags else 0.0
        chars += sum(len(h.doc.page_content) for h in hits)
        n_chunks += len(hits)
    n = len(golden)
    return RetrievalScores(hits_ok / n, rr_sum / n, prec_sum / n, chars / max(n_chunks, 1), n)
