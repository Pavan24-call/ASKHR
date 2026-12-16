"""Central configuration. Everything can be overridden with environment variables / .env."""
from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


def _env(name: str, default=None):
    value = os.getenv(name)
    return value if value not in (None, "") else default


def google_api_key() -> str | None:
    return _env("GOOGLE_API_KEY") or _env("GEMINI_API_KEY")


@dataclass(frozen=True)
class Settings:
    policy_dir: Path = ROOT / "data" / "policies"
    index_dir: Path = ROOT / "data" / "index"

    # chunking
    chunk_strategy: str = "recursive"  # "recursive" | "fixed"
    chunk_size: int = 600
    chunk_overlap: int = 100

    # retrieval
    retrieval_mode: str = "hybrid"  # "hybrid" | "bm25" | "dense"
    top_k: int = 4
    bm25_weight: float = 0.5  # dense weight = 1 - bm25_weight (used in RRF fusion)

    # embeddings: "hashing*" (offline) | "gemini" | "huggingface"
    embedding_provider: str = "hashing"
    embedding_model: str = ""

    # generation: "gemini" | "offline" (extractive, no API key needed)
    llm_provider: str = "offline"
    llm_model: str = "gemini-2.5-flash"
    prompt_version: str = "v2"
    helpdesk_email: str = "hr-helpdesk@acme-example.com"

    @classmethod
    def from_env(cls, **overrides) -> "Settings":
        has_key = bool(google_api_key())
        base = cls(
            policy_dir=Path(_env("ASKHR_POLICY_DIR", cls.policy_dir)),
            index_dir=Path(_env("ASKHR_INDEX_DIR", cls.index_dir)),
            chunk_strategy=_env("ASKHR_CHUNK_STRATEGY", cls.chunk_strategy),
            chunk_size=int(_env("ASKHR_CHUNK_SIZE", cls.chunk_size)),
            chunk_overlap=int(_env("ASKHR_CHUNK_OVERLAP", cls.chunk_overlap)),
            retrieval_mode=_env("ASKHR_RETRIEVAL_MODE", cls.retrieval_mode),
            top_k=int(_env("ASKHR_TOP_K", cls.top_k)),
            bm25_weight=float(_env("ASKHR_BM25_WEIGHT", cls.bm25_weight)),
            embedding_provider=_env("ASKHR_EMBEDDING_PROVIDER", "gemini" if has_key else "hashing"),
            embedding_model=_env("ASKHR_EMBEDDING_MODEL", ""),
            llm_provider=_env("ASKHR_LLM_PROVIDER", "gemini" if has_key else "offline"),
            llm_model=_env("ASKHR_LLM_MODEL", cls.llm_model),
            prompt_version=_env("ASKHR_PROMPT_VERSION", cls.prompt_version),
            helpdesk_email=_env("ASKHR_HELPDESK_EMAIL", cls.helpdesk_email),
        )
        return replace(base, **overrides) if overrides else base

    def with_(self, **overrides) -> "Settings":
        return replace(self, **overrides)

    @property
    def uses_gemini(self) -> bool:
        return self.llm_provider == "gemini"
