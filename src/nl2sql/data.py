"""Spider dataset loading."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_json(path: str | Path) -> Any:
    with Path(path).open(encoding="utf-8") as handle:
        return json.load(handle)


def load_spider(dev_path: str | Path, tables_path: str | Path) -> tuple[list[dict], dict, list[str]]:
    examples = load_json(dev_path)
    schemas = load_json(tables_path)
    schema_by_db = {schema["db_id"]: schema for schema in schemas}
    database_ids = sorted({example["db_id"] for example in examples})

    unknown = set(database_ids) - set(schema_by_db)
    if unknown:
        raise ValueError(f"Examples reference unknown database IDs: {sorted(unknown)}")
    return examples, schema_by_db, database_ids

