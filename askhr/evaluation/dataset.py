from __future__ import annotations

import json
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parents[2] / "eval"


def load_golden(path: str | Path | None = None) -> list[dict]:
    return json.loads(Path(path or EVAL_DIR / "golden_set.json").read_text())


def load_unanswerable(path: str | Path | None = None) -> list[str]:
    return json.loads(Path(path or EVAL_DIR / "unanswerable.json").read_text())
