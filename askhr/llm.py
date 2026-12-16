"""Answer generators.

* ``GeminiAnswerer``      - LangChain prompt | ChatGoogleGenerativeAI | parser (production path)
* ``ExtractiveAnswerer``  - offline fallback: picks the most relevant sentences from the retrieved
  passages and cites them. No API key needed, used for tests/CI/demos and as an outage fallback.
"""
from __future__ import annotations

import math
import re
from typing import Protocol, Sequence

from langchain_core.output_parsers import StrOutputParser

from .prompts import NOT_FOUND, format_context, get_prompt
from .retriever import Hit
from .settings import Settings, google_api_key
from .text_utils import synonym_groups, tokenize


class Answerer(Protocol):
    name: str

    def answer(self, question: str, hits: Sequence[Hit]) -> str: ...


# --------------------------------------------------------------------------- Gemini
def get_chat_model(settings: Settings):
    from langchain_google_genai import ChatGoogleGenerativeAI

    key = google_api_key()
    if not key:
        raise RuntimeError("Set GOOGLE_API_KEY (or GEMINI_API_KEY) to use Gemini.")
    return ChatGoogleGenerativeAI(model=settings.llm_model, temperature=0.0, google_api_key=key)


class GeminiAnswerer:
    def __init__(self, settings: Settings, llm=None):
        self.name = f"gemini:{settings.llm_model}"
        self.helpdesk_email = settings.helpdesk_email
        self.llm = llm or get_chat_model(settings)
        self.chain = get_prompt(settings.prompt_version) | self.llm | StrOutputParser()

    def answer(self, question: str, hits: Sequence[Hit]) -> str:
        if not hits:
            return NOT_FOUND.format(helpdesk_email=self.helpdesk_email)
        return self.chain.invoke(
            {
                "context": format_context([h.doc for h in hits]),
                "question": question,
                "helpdesk_email": self.helpdesk_email,
            }
        ).strip()


# ------------------------------------------------------------------------ Extractive
_HEADING_RE = re.compile(r"^(\d+(?:\.\d+)*)[.)]?\s+([^.:]{3,90})[.:]\s+(.*)$", re.S)
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(])")
_NUMERIC_INTENT = re.compile(r"\b(how (many|much|long|often|soon)|limit|cap|maximum|minimum|amount|days|weeks)\b", re.I)


class ExtractiveAnswerer:
    name = "offline-extractive"

    def __init__(self, helpdesk_email: str = "hr-helpdesk@acme-example.com", max_sentences: int = 3):
        self.helpdesk_email = helpdesk_email
        self.max_sentences = max_sentences

    def _candidates(self, hits: Sequence[Hit]):
        for h_idx, hit in enumerate(hits):
            for p_idx, para in enumerate(p for p in hit.doc.page_content.split("\n\n") if p.strip()):
                heading, body = "", para
                m = _HEADING_RE.match(para.strip())
                if m:
                    heading, body = m.group(2), m.group(3)
                for s_idx, sent in enumerate(_SENT_SPLIT.split(body.strip())):
                    sent = sent.strip()
                    if len(sent) > 12:
                        toks = set(tokenize(sent)) | set(tokenize(heading))
                        yield h_idx, p_idx * 100 + s_idx, sent, toks

    def answer(self, question: str, hits: Sequence[Hit]) -> str:
        not_found = NOT_FOUND.format(helpdesk_email=self.helpdesk_email)
        groups = synonym_groups(question)  # question token -> {token, synonyms}
        q_tokens = set(groups)
        cands = list(self._candidates(hits))
        if not q_tokens or not cands:
            return not_found

        n = len(cands)
        idf = {t: math.log(1 + n / (1 + sum(bool(groups[t] & c[3]) for c in cands))) for t in q_tokens}
        total = sum(idf.values())
        numeric = bool(_NUMERIC_INTENT.search(question))

        scored = []
        for h_idx, pos, sent, toks in cands:
            matched = {t for t in q_tokens if groups[t] & toks}
            if not matched:
                continue
            coverage = sum(idf[t] for t in matched) / total
            score = coverage / (1 + 0.1 * h_idx)
            if numeric and re.search(r"\d", sent):
                score += 0.08
            scored.append((score, coverage, len(matched), h_idx, pos, sent))
        if not scored:
            return not_found

        scored.sort(key=lambda x: x[0], reverse=True)
        best_score, best_cov, best_matched = scored[0][:3]
        needs_two = len(q_tokens) >= 3
        if best_cov < 0.4 or (needs_two and best_matched < 2):
            return not_found

        chosen = [c for c in scored if c[0] >= 0.85 * best_score][: self.max_sentences]  # best first
        lines = [f"{c[5]} [{c[3] + 1}]" for c in chosen]
        return lines[0] if len(lines) == 1 else "\n".join(f"- {line}" for line in lines)


def get_answerer(settings: Settings) -> Answerer:
    if settings.llm_provider == "gemini":
        return GeminiAnswerer(settings)
    if settings.llm_provider == "offline":
        return ExtractiveAnswerer(settings.helpdesk_email)
    raise ValueError(f"Unknown llm_provider {settings.llm_provider!r}")
