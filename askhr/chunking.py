"""Chunking strategies compared in the project: fixed-size vs recursive."""
from __future__ import annotations

from langchain_core.documents import Document
from langchain_text_splitters import CharacterTextSplitter, RecursiveCharacterTextSplitter

STRATEGIES = ("fixed", "recursive")


def make_splitter(strategy: str, chunk_size: int, chunk_overlap: int):
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")
    if strategy == "fixed":
        # Blind character windows: ignores sentence / section boundaries.
        return CharacterTextSplitter(
            separator="", chunk_size=chunk_size, chunk_overlap=chunk_overlap, length_function=len
        )
    if strategy == "recursive":
        # Prefers paragraph -> line -> sentence -> word boundaries before cutting mid-word.
        return RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", "; ", ", ", " ", ""],
        )
    raise ValueError(f"Unknown chunking strategy {strategy!r}; choose from {STRATEGIES}")


def split_documents(
    docs: list[Document], strategy: str = "recursive", chunk_size: int = 600, chunk_overlap: int = 100
) -> list[Document]:
    splitter = make_splitter(strategy, chunk_size, chunk_overlap)
    chunks: list[Document] = []
    counters: dict[tuple, int] = {}
    for chunk in splitter.split_documents(docs):
        text = chunk.page_content.strip()
        if not text:
            continue
        key = (chunk.metadata["source"], chunk.metadata["page"])
        n = counters.get(key, 0)
        counters[key] = n + 1
        meta = dict(chunk.metadata, chunk_id=f"{key[0]}:p{key[1]}:c{n}", strategy=strategy)
        chunks.append(Document(page_content=text, metadata=meta))
    return chunks
