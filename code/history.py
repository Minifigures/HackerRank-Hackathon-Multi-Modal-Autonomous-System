"""Deterministic user history join.

User history contributes ONLY ``user_history_risk`` and/or ``manual_review_required``
(read straight from the pre-computed ``history_flags`` column). It NEVER influences
claim_status, severity, issue_type, or object_part. This separation is the core
fairness invariant of the system and is enforced again in evaluation/safety_audit.py.
"""
from __future__ import annotations

import csv
from functools import lru_cache
from pathlib import Path
from typing import Dict, List

from config import USER_HISTORY

_HISTORY_FLAG_VALUES = ("user_history_risk", "manual_review_required")


@lru_cache(maxsize=1)
def _load(path: str) -> Dict[str, dict]:
    rows: Dict[str, dict] = {}
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            rows[row["user_id"]] = row
    return rows


def history_row(user_id: str, path: Path = USER_HISTORY) -> dict:
    return _load(str(path)).get(user_id, {})


def history_risk_flags(user_id: str, path: Path = USER_HISTORY) -> List[str]:
    """Return the subset of history-derived risk flags for this user."""
    row = history_row(user_id, path)
    raw = (row.get("history_flags") or "none").strip().lower()
    if raw in ("", "none"):
        return []
    found = [f for f in _HISTORY_FLAG_VALUES if f in raw]
    return found


def history_summary(user_id: str, path: Path = USER_HISTORY) -> str:
    return history_row(user_id, path).get("history_summary", "")
