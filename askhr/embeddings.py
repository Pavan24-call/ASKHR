"""Embedding providers.

* ``gemini``       - Google Generative AI embeddings (needs GOOGLE_API_KEY)
* ``huggingface``  - any sentence-transformers model (pip install langchain-huggingface sentence-transformers)
* ``hashing[-word|-char]`` - offline, deterministic, dependency-light embeddings used for tests,
  CI and demos when no API key / model download is possible.
"""
from __future__ import annotations

import numpy as np
from langchain_core.embeddings import Embeddings
from sklearn.feature_extraction.text import HashingVectorizer

from .text_utils import tokenize

DEFAULT_MODELS = {
    "gemini": "models/gemini-embedding-001",
    "huggingface": "sentence-transformers/all-MiniLM-L6-v2",
}


class HashingEmbeddings(Embeddings):
    """Feature-hashed bag of stemmed words/bigrams and/or character n-grams (L2-normalised)."""

    def __init__(self, mode: str = "both", n_features: int = 2048):
        if mode not in {"both", "word", "char"}:
            raise ValueError("mode must be one of both|word|char")
        self.mode = mode
        self.n_features = n_features
        self._word = HashingVectorizer(
            analyzer=lambda t: _word_features(t),
            n_features=n_features,
            alternate_sign=False,
            norm="l2",
        )
        self._char = HashingVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            n_features=n_features,
            alternate_sign=False,
            norm="l2",
            lowercase=True,
        )

    def _encode(self, texts: list[str]) -> np.ndarray:
        parts = []
        if self.mode in ("both", "word"):
            parts.append(self._word.transform(texts).toarray())
        if self.mode in ("both", "char"):
            parts.append(self._char.transform([" ".join(tokenize(t)) for t in texts]).toarray())
        mat = np.hstack(parts).astype("float32")
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        return mat / np.clip(norms, 1e-9, None)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._encode(list(texts)).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self._encode([text])[0].tolist()


def _word_features(text: str) -> list[str]:
    toks = tokenize(text)
    return toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]


def get_embeddings(provider: str = "hashing", model: str = "") -> Embeddings:
    provider = (provider or "hashing").lower()
    if provider.startswith("hashing"):
        mode = provider.split("-", 1)[1] if "-" in provider else "both"
        return HashingEmbeddings(mode=mode)
    if provider == "gemini":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        from .settings import google_api_key

        key = google_api_key()
        if not key:
            raise RuntimeError("Set GOOGLE_API_KEY (or GEMINI_API_KEY) to use Gemini embeddings.")
        return GoogleGenerativeAIEmbeddings(model=model or DEFAULT_MODELS["gemini"], google_api_key=key)
    if provider == "huggingface":
        try:
            from langchain_huggingface import HuggingFaceEmbeddings
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError(
                "pip install langchain-huggingface sentence-transformers to use HuggingFace embeddings"
            ) from exc
        return HuggingFaceEmbeddings(
            model_name=model or DEFAULT_MODELS["huggingface"], encode_kwargs={"normalize_embeddings": True}
        )
    raise ValueError(f"Unknown embedding provider {provider!r}")
