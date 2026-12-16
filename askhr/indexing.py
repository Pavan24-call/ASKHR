"""Build / load / persist the hybrid index (with automatic invalidation)."""
from __future__ import annotations

import json
import logging

from .chunking import split_documents
from .embeddings import get_embeddings
from .loader import corpus_signature, load_policies
from .retriever import HybridRetriever
from .settings import Settings

log = logging.getLogger(__name__)


def index_fingerprint(s: Settings) -> dict:
    return {
        "corpus": corpus_signature(s.policy_dir),
        "chunk_strategy": s.chunk_strategy,
        "chunk_size": s.chunk_size,
        "chunk_overlap": s.chunk_overlap,
        "embedding_provider": s.embedding_provider,
        "embedding_model": s.embedding_model,
    }


def build_retriever(s: Settings, persist: bool = True) -> HybridRetriever:
    docs = load_policies(s.policy_dir)
    chunks = split_documents(docs, s.chunk_strategy, s.chunk_size, s.chunk_overlap)
    retriever = HybridRetriever(
        chunks,
        get_embeddings(s.embedding_provider, s.embedding_model),
        mode=s.retrieval_mode,
        top_k=s.top_k,
        bm25_weight=s.bm25_weight,
    )
    if persist:
        retriever.save(s.index_dir, meta=index_fingerprint(s))
        log.info("Indexed %d chunks from %d pages -> %s", len(chunks), len(docs), s.index_dir)
    return retriever


def load_or_build(s: Settings, force_rebuild: bool = False) -> HybridRetriever:
    meta_path = s.index_dir / "meta.json"
    if not force_rebuild and meta_path.exists():
        try:
            if json.loads(meta_path.read_text()) == index_fingerprint(s):
                return HybridRetriever.load(
                    s.index_dir,
                    get_embeddings(s.embedding_provider, s.embedding_model),
                    mode=s.retrieval_mode,
                    top_k=s.top_k,
                    bm25_weight=s.bm25_weight,
                )
        except Exception as exc:  # corrupt / incompatible index -> rebuild
            log.warning("Could not load saved index (%s); rebuilding", exc)
    return build_retriever(s)
