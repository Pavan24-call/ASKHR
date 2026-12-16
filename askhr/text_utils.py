"""Tokenisation shared by BM25, the offline embeddings and the offline answerer.

The tokenizer deliberately keeps identifiers such as ``HR-LV-004`` or ``T-12`` as whole
tokens (in addition to their parts) so that exact-term queries hit via BM25.
"""
from __future__ import annotations

import re

STOPWORDS = frozenset(
    """a an and are as at be been but by can could did do does for from had has have how i if in into
    is it its me my of on or our shall should so than that the their them then there these they this
    to was we were what when where which who whom why will with would you your am any all also not
    per tell about get gets got much many long""".split()
)

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-/][a-z0-9]+)*")
_NUM_COMMA_RE = re.compile(r"(?<=\d),(?=\d)")


def stem(word: str) -> str:
    """A tiny, dependency-free stemmer (consistent between index time and query time)."""
    if not word.isalpha() or len(word) <= 3:
        return word
    word = word.replace("ization", "isation").replace("izing", "ising")
    if word.endswith(("ize", "ized", "izes")):
        word = word.replace("iz", "is")
    if word.endswith("ies") and len(word) > 4:
        word = word[:-3] + "y"
    elif word.endswith(("sses", "ches", "shes", "xes")):
        word = word[:-2]
    elif word.endswith("s") and not word.endswith(("ss", "us", "is")):
        word = word[:-1]
    for suffix in ("ation", "ment", "ing", "ed"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            word = word[: -len(suffix)]
            break
    if word.endswith("e") and len(word) > 4:
        word = word[:-1]
    return word


# Small HR-domain synonym table used for *query expansion* (query side only). Extend it with your
# organisation's vocabulary; it mainly helps lexical (BM25) matching, e.g. "mileage" -> "per km".
SYNONYMS = {
    "mileage": ["km", "personal", "car"],
    "own": ["personal"],
    "vacation": ["annual", "leave"],
    "pto": ["annual", "leave"],
    "wfh": ["work", "from", "home"],
    "boss": ["manager"],
    "supervisor": ["manager"],
    "doctor": ["medical", "practitioner"],
    "mediclaim": ["insurance", "health"],
    "enrollment": ["enrolment"],
    "taxi": ["cab"],
    "uber": ["cab"],
    "flight": ["air"],
    "plane": ["air"],
    "stay": ["hotel", "accommodation"],
    "lodging": ["hotel", "accommodation"],
    "salary": ["pay"],
    "claim": ["reimbursable", "reimbursed"],
    "refund": ["reimbursed", "reimbursement"],
    "reimburse": ["reimbursement", "claim"],
    "baby": ["child", "newborn"],
    "newborn": ["child"],
    "sick": ["medical"],
    "wedding": ["marriage"],
    "death": ["bereavement"],
    "funeral": ["bereavement"],
    "remote": ["home"],
    "abroad": ["international"],
    "overseas": ["international"],
    "counseling": ["counselling"],
    "therapy": ["counselling", "mental"],
}


def expand_query(query: str) -> str:
    """Append domain synonyms of query words (used for retrieval; the original text is kept)."""
    extra: list[str] = []
    for raw in re.findall(r"[a-z]+", query.lower()):
        extra.extend(SYNONYMS.get(raw, []))
    return query if not extra else f"{query} {' '.join(extra)}"


def synonym_groups(question: str) -> dict[str, set[str]]:
    """token -> {token + stemmed synonyms}; lets the offline answerer match 'mileage' with 'per km'."""
    groups: dict[str, set[str]] = {}
    for raw in re.findall(r"[a-z0-9]+(?:[-/][a-z0-9]+)*", question.lower()):
        for tok in tokenize(raw):
            groups.setdefault(tok, {tok}).update(t for w in SYNONYMS.get(raw, []) for t in tokenize(w))
    return groups


def tokenize(text: str, keep_stopwords: bool = False) -> list[str]:
    text = _NUM_COMMA_RE.sub("", text.lower())  # 5,00,000 -> 500000
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall(text):
        parts = [raw] if not re.search(r"[-/]", raw) else [raw, *re.split(r"[-/]", raw)]
        for part in parts:
            if not part or (not keep_stopwords and part in STOPWORDS):
                continue
            tokens.append(stem(part))
    return tokens


def normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()
