"""PDF loading: one LangChain ``Document`` per page, with clean text and page metadata."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

from langchain_core.documents import Document
from pypdf import PdfReader

# A line that starts a numbered section / clause, e.g. "4.2 Sick leave" or "3. Hotels"
_SECTION_START = re.compile(r"^\d+(\.\d+)*[.)]?\s+[A-Z]")
_PAGE_FOOTER = re.compile(r"(^|\s)page\s+\d+(\s*(of|/)\s*\d+)?\s*$", re.I)
_FOOTER_HINT = re.compile(r"confidential.*internal use|internal use only", re.I)
_LONE_PAGE_NO = re.compile(r"^(page\s*)?\d+(\s*(of|/)\s*\d+)?$", re.I)


def _is_heading_like(line: str) -> bool:
    """Short line without sentence punctuation (titles, section headings, 'a | b' metadata lines).

    A numbered clause that already carries body text ("1.1 Purpose. This policy ...") is not a heading.
    """
    if " | " in line:
        return True
    if _SECTION_START.match(line) and re.search(r"[A-Za-z]\.\s+\S", line):
        return False
    return len(line) <= 60 and not line.endswith((".", ",", ";", ":")) and not line[0].islower()


def _shape(line: str) -> str:
    return re.sub(r"\d+", "#", line.lower())


def find_boilerplate(pages_lines: list[list[str]]) -> set[str]:
    """Lines repeated on 2+ pages (running headers / footers), with page numbers normalised."""
    if len(pages_lines) < 2:
        return set()
    counts: dict[str, int] = {}
    for lines in pages_lines:
        for shape in {_shape(ln) for ln in lines if len(ln) < 120}:
            counts[shape] = counts.get(shape, 0) + 1
    return {shape for shape, n in counts.items() if n >= 2}


def clean_page_text(raw: str, boilerplate: set[str] | None = None) -> str:
    """Drop headers/footers, then re-flow wrapped PDF lines into paragraphs.

    Numbered clauses and heading-like lines start new paragraphs, so the recursive splitter can
    respect clause boundaries.
    """
    boilerplate = boilerplate or set()
    lines = [ln.strip() for ln in raw.replace("\x00", "").splitlines()]
    lines = [
        ln for ln in lines
        if ln and not _LONE_PAGE_NO.match(ln) and not _PAGE_FOOTER.search(ln)
        and not (len(ln) < 100 and _FOOTER_HINT.search(ln)) and _shape(ln) not in boilerplate
    ]
    paragraphs: list[str] = []
    prev_heading = True
    for line in lines:
        heading = _is_heading_like(line)
        if _SECTION_START.match(line) or heading or prev_heading or not paragraphs:
            paragraphs.append(line)
        else:
            paragraphs[-1] += " " + line
        prev_heading = heading
    return "\n\n".join(re.sub(r"[ \t]+", " ", p) for p in paragraphs)


def load_pdf(path: str | Path) -> list[Document]:
    path = Path(path)
    reader = PdfReader(str(path))
    raw_pages = [page.extract_text() or "" for page in reader.pages]
    boiler = find_boilerplate([[ln.strip() for ln in t.splitlines() if ln.strip()] for t in raw_pages])
    docs: list[Document] = []
    title = path.stem.replace("_", " ").title()
    for i, raw in enumerate(raw_pages, start=1):
        text = clean_page_text(raw, boiler)
        if not text:
            continue
        if i == 1:
            title = text.split("\n", 1)[0][:120]
        docs.append(Document(page_content=text, metadata={"source": path.name, "page": i, "title": title}))
    return docs


def list_pdfs(policy_dir: str | Path) -> list[Path]:
    return sorted(Path(policy_dir).glob("*.pdf"))


def load_policies(policy_dir: str | Path) -> list[Document]:
    docs: list[Document] = []
    for pdf in list_pdfs(policy_dir):
        docs.extend(load_pdf(pdf))
    if not docs:
        raise FileNotFoundError(f"No readable PDF policies found in {policy_dir}")
    return docs


def corpus_signature(policy_dir: str | Path) -> str:
    """Fingerprint of the policy folder, used to invalidate a persisted index."""
    h = hashlib.sha256()
    for pdf in list_pdfs(policy_dir):
        h.update(pdf.name.encode())
        h.update(pdf.read_bytes())
    return h.hexdigest()[:16]
