"""Small dependency-free helpers shared by pipeline components."""

from __future__ import annotations

import re
from typing import Any


def tokenize(text: str) -> list[str]:
    return re.findall(r"[A-Za-z_][A-Za-z0-9_]*", str(text).lower())


def e5_query(text: str) -> str:
    return "query: " + (text or "").strip()


def e5_passage(text: str) -> str:
    return "passage: " + (text or "").strip()


def normalize_identifier(value: str | None) -> str:
    return "" if value is None else value.strip().strip('`"[]').strip().lower()


def score_gap_ratio(best: Any, second: Any) -> float:
    best_value = float(best or 0.0)
    second_value = float(second or 0.0)
    return (best_value - second_value) / (abs(best_value) + 1e-6)


def clean_sql(sql: str) -> str:
    """Remove common model wrappers and keep exactly one SQL statement."""

    value = (sql or "").strip()
    value = re.sub(r"^```sql\s*|^```\s*|```$", "", value, flags=re.IGNORECASE).strip()
    value = re.sub(r"^\s*sql\s*:\s*", "", value, flags=re.IGNORECASE).strip()
    value = re.sub(r"\s+", " ", value.replace("\n", " ")).strip()
    statements = [part.strip() for part in value.split(";") if part.strip()]
    return statements[0] if statements else value
