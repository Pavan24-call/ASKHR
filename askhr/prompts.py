"""Prompt versions. ``v1`` is the naive baseline, ``v2`` is the tuned prompt (see README)."""
from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate

PROMPT_V1 = """You are an HR assistant. Answer the employee's question using the context below.

Context:
{context}

Question: {question}
Answer:"""

PROMPT_V2 = """You are AskHR, the HR policy assistant of Acme Technologies. Answer the employee's question
using ONLY the numbered context passages below, which come from official HR policy documents.

Rules:
1. Ground every statement in the context. Never use outside knowledge or guess.
2. Cite the passages you used inline as [1], [2] ... immediately after the relevant statement.
3. Quote numbers, limits, durations, amounts and form names exactly as written, and include any
   eligibility conditions, exceptions or deadlines that apply.
4. Be concise: 1-4 sentences, or a short bullet list when several items are asked for.
5. If the context does not contain the answer, reply exactly:
   "I couldn't find this in the HR policies. Please contact {helpdesk_email}."

Context:
{context}

Question: {question}

Answer:"""

PROMPTS = {"v1": PROMPT_V1, "v2": PROMPT_V2}
NOT_FOUND = "I couldn't find this in the HR policies. Please contact {helpdesk_email}."


def get_prompt(version: str) -> ChatPromptTemplate:
    if version not in PROMPTS:
        raise ValueError(f"Unknown prompt version {version!r}; choose from {sorted(PROMPTS)}")
    return ChatPromptTemplate.from_template(PROMPTS[version])


def format_context(docs) -> str:
    blocks = []
    for i, d in enumerate(docs, 1):
        m = d.metadata
        blocks.append(f"[{i}] (source: {m['source']}, page {m['page']})\n{d.page_content}")
    return "\n\n".join(blocks)
