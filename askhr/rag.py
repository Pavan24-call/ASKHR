"""The AskHR pipeline: retrieve (hybrid) -> generate (Gemini / offline) -> cite sources."""
from __future__ import annotations

import logging
import re
import time
from dataclasses import asdict, dataclass, field

from .indexing import load_or_build
from .llm import Answerer, ExtractiveAnswerer, get_answerer
from .prompts import NOT_FOUND
from .retriever import Hit, HybridRetriever
from .settings import Settings

log = logging.getLogger(__name__)
_CITE_RE = re.compile(r"\[(\d+)\]")


@dataclass
class Source:
    id: int  # citation number as used in the answer, e.g. [1]
    file: str
    page: int
    snippet: str
    score: float
    bm25_rank: int | None = None
    dense_rank: int | None = None


@dataclass
class RagResponse:
    question: str
    answer: str
    sources: list[Source]  # passages actually cited in the answer
    retrieved: list[Source]  # everything retrieved (for debugging / evaluation)
    contexts: list[str]  # raw retrieved chunk texts (RAGAS input)
    answerer: str
    latency_s: float
    answered: bool = True  # False when the assistant declined (no supporting policy text)
    warning: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


class AskHR:
    def __init__(self, retriever: HybridRetriever, answerer: Answerer, settings: Settings):
        self.retriever = retriever
        self.answerer = answerer
        self.settings = settings
        self._fallback = ExtractiveAnswerer(settings.helpdesk_email)

    @classmethod
    def from_settings(cls, settings: Settings | None = None, force_rebuild: bool = False) -> "AskHR":
        settings = settings or Settings.from_env()
        return cls(load_or_build(settings, force_rebuild), get_answerer(settings), settings)

    @staticmethod
    def _source(i: int, hit: Hit) -> Source:
        text = " ".join(hit.doc.page_content.split())
        return Source(
            id=i,
            file=hit.doc.metadata["source"],
            page=hit.doc.metadata["page"],
            snippet=text if len(text) <= 400 else text[:397] + "...",
            score=round(hit.score, 5),
            bm25_rank=hit.bm25_rank,
            dense_rank=hit.dense_rank,
        )

    def ask(self, question: str, top_k: int | None = None, mode: str | None = None) -> RagResponse:
        question = (question or "").strip()
        start = time.perf_counter()
        if not question:
            raise ValueError("Question must not be empty")

        hits = self.retriever.search(question, top_k=top_k, mode=mode)
        warning = None
        try:
            answer = self.answerer.answer(question, hits)
        except Exception as exc:  # network / quota / safety errors -> degrade gracefully
            log.exception("Answer generation failed; falling back to extractive answer")
            warning = f"LLM unavailable ({type(exc).__name__}); showing an extractive answer instead."
            answer = self._fallback.answer(question, hits)

        retrieved = [self._source(i, h) for i, h in enumerate(hits, 1)]
        declined = answer.strip() == NOT_FOUND.format(helpdesk_email=self.settings.helpdesk_email)
        cited_ids = sorted({int(n) for n in _CITE_RE.findall(answer) if 1 <= int(n) <= len(hits)})
        if declined:
            sources = []
        else:
            sources = [s for s in retrieved if s.id in cited_ids] or retrieved[:1]
        return RagResponse(
            question=question,
            answer=answer,
            sources=sources,
            retrieved=retrieved,
            contexts=[h.doc.page_content for h in hits],
            answerer=self.answerer.name,
            latency_s=round(time.perf_counter() - start, 3),
            answered=not declined,
            warning=warning,
        )
