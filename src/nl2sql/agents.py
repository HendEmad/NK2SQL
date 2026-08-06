"""Generation, SQL shape validation, execution, and repair agents."""

from __future__ import annotations

import difflib
import re
import sqlite3
from pathlib import Path
from typing import Any, ClassVar

import sqlglot
from sqlglot import expressions as exp

from .config import PipelineConfig
from .utils import clean_sql


class ShapeChecker:
    KEYWORDS: ClassVar[dict[str, tuple[str, ...]]] = {
        "count": ("how many", "number of", "count", "كم", "عدد", "كام"),
        "avg": ("average", "avg", "mean", "متوسط"),
        "sum": ("total", "sum", "اجمالي", "مجموع"),
        "min": ("minimum", "min", "smallest", "oldest", "least", "اقل", "أقل", "أصغر"),
        "max": ("maximum", "max", "largest", "newest", "most", "highest", "أكبر", "أعلى"),
    }

    def expected(self, question: str) -> dict[str, Any]:
        text = (question or "").lower()
        aggregate = next(
            (name for name, words in self.KEYWORDS.items() if any(word in text for word in words)),
            None,
        )
        grouped = any(word in text for word in ("each", "per", "for each", "لكل"))
        distinct = any(word in text for word in ("distinct", "different", "unique", "مختلف", "فريدة"))
        ranked = any(
            word in text
            for word in ("top", "first", "last", "highest", "lowest", "most", "least", "الأعلى")
        )
        expected_columns = 2 if aggregate and grouped else (1 if aggregate else None)
        if " and " in text and expected_columns is not None:
            expected_columns = max(2, expected_columns)
        return {
            "aggregate": aggregate,
            "grouped": grouped,
            "distinct": distinct,
            "ranked": ranked,
            "expected_columns": expected_columns,
        }

    @staticmethod
    def actual(sql: str) -> dict[str, Any]:
        try:
            tree = sqlglot.parse_one(sql, read="sqlite")
        except sqlglot.errors.ParseError:
            return {"parse_ok": False}
        select = tree.find(exp.Select)
        if select is None:
            return {"parse_ok": False}
        aggregates = {
            node.__class__.__name__.lower()
            for node in tree.walk()
            if isinstance(node, (exp.Count, exp.Sum, exp.Avg, exp.Min, exp.Max))
        }
        return {
            "parse_ok": True,
            "columns": len(select.expressions or []),
            "distinct": bool(select.args.get("distinct")),
            "grouped": tree.find(exp.Group) is not None,
            "ordered": tree.find(exp.Order) is not None,
            "limited": tree.find(exp.Limit) is not None,
            "aggregates": aggregates,
        }

    def validate(self, question: str, sql: str) -> tuple[list[str], dict, dict]:
        expected, actual = self.expected(question), self.actual(sql)
        if not actual.get("parse_ok"):
            return ["unparseable_sql"], expected, actual
        issues: list[str] = []
        aggregate = expected["aggregate"]
        if aggregate and not actual["aggregates"]:
            issues.append("missing_aggregation")
        elif aggregate and aggregate not in actual["aggregates"]:
            issues.append(f"wrong_aggregation_expected_{aggregate}")
        if expected["grouped"] and not actual["grouped"]:
            issues.append("missing_group_by")
        if expected["distinct"] and not actual["distinct"]:
            issues.append("missing_distinct")
        if expected["expected_columns"] and actual["columns"] < expected["expected_columns"]:
            issues.append(f"too_few_columns_expected_{expected['expected_columns']}")
        if expected["ranked"] and not (actual["ordered"] or actual["limited"]):
            issues.append("maybe_missing_order_or_limit")
        return issues, expected, actual

    @staticmethod
    def constraints(issues: list[str], expected: dict) -> str:
        if not issues:
            return ""
        rules = ["Shape constraints:"]
        for issue in issues:
            if issue in {"missing_aggregation"} or issue.startswith("wrong_aggregation"):
                rules.append(f"- Use {expected['aggregate'].upper()} aggregation.")
            elif issue == "missing_group_by":
                rules.append("- Add GROUP BY for the requested per-item result.")
            elif issue == "missing_distinct":
                rules.append("- Use DISTINCT for unique results.")
            elif issue.startswith("too_few_columns"):
                rules.append(f"- Select at least {expected['expected_columns']} columns.")
            elif issue == "maybe_missing_order_or_limit":
                rules.append("- Use ORDER BY and LIMIT when selecting an extreme result.")
            elif issue == "unparseable_sql":
                rules.append("- Return valid, parseable SQLite SQL.")
        return "\n".join(rules)


class SQLGenerator:
    TEMPLATE = """You are a {dialect} expert. Use only the schema below.
Generate exactly one SQL query that answers the question.

Rules:
- Use table and column names exactly as written.
- Do not invent tables or columns.
- Return SQL only, without Markdown or explanation.

Schema:
{schema}

{constraints}

Question:
{question}

SQL:
"""

    def __init__(self, model_name: str, load_in_4bit: bool = True):
        self.model_name = model_name
        self.load_in_4bit = load_in_4bit
        self.tokenizer = None
        self.model = None

    def load(self) -> None:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        except ImportError as error:
            raise RuntimeError(
                "Generation requires the 'models' extra: pip install -e '.[models]'"
            ) from error
        quantization = None
        if self.load_in_4bit:
            quantization = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
            )
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            quantization_config=quantization,
            device_map="auto",
            trust_remote_code=True,
        )
        self.model.eval()

    def prompt(self, question: str, schema: str, constraints: str = "") -> str:
        return self.TEMPLATE.format(
            dialect="SQLite", schema=schema.strip(), question=question.strip(), constraints=constraints
        )

    def generate(self, prompt: str, max_tokens: int) -> str:
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("The generator is not loaded; call load() first")
        import torch

        messages = [{"role": "user", "content": prompt}]
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(text, return_tensors="pt").to(self.model.device)
        with torch.inference_mode():
            output = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=False,
                num_beams=1,
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        generated = self.tokenizer.decode(
            output[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True
        )
        return clean_sql(generated)


class SQLExecutor:
    def __init__(self, database_root: str | Path):
        self.database_root = Path(database_root)

    def execute(self, db_id: str, sql: str) -> tuple[str, list | None, str | None]:
        database = self.database_root / db_id / f"{db_id}.sqlite"
        if not database.exists():
            return "error", None, f"Database not found: {database}"
        try:
            statements = sqlglot.parse(sql, read="sqlite")
            if len(statements) != 1 or not isinstance(statements[0], exp.Query):
                return "error", None, "Only one read-only query is allowed"
            with sqlite3.connect(f"file:{database.as_posix()}?mode=ro", uri=True) as connection:
                connection.execute("PRAGMA query_only = ON")
                rows = connection.execute(sql).fetchall()
            return "ok", rows, None
        except (sqlite3.Error, sqlglot.errors.ParseError) as error:
            return "error", None, str(error)


class DeterministicRepair:
    def __init__(self, schema_by_db: dict[str, dict]):
        self.schema_by_db = schema_by_db

    def identifiers(self, db_id: str) -> tuple[set[str], set[str]]:
        schema = self.schema_by_db.get(db_id, {})
        tables = set(schema.get("table_names_original", []))
        columns = {
            name for table_id, name in schema.get("column_names_original", []) if table_id >= 0
        }
        return tables, columns

    @staticmethod
    def closest(value: str, candidates: set[str], cutoff: float = 0.85) -> str | None:
        exact = next((item for item in candidates if item.lower() == value.lower()), None)
        if exact:
            return exact
        matches = difflib.get_close_matches(value, sorted(candidates), n=1, cutoff=cutoff)
        return matches[0] if matches else None

    def repair(self, db_id: str, sql: str, error: str | None) -> str | None:
        tables, columns = self.identifiers(db_id)
        message = error or ""
        match = re.search(r"no such table:\s*([A-Za-z_][A-Za-z0-9_]*)", message, re.IGNORECASE)
        candidates = tables
        if not match:
            match = re.search(r"no such column:\s*([\w.]+)", message, re.IGNORECASE)
            candidates = columns
        if not match:
            return None
        missing = match.group(1).split(".")[-1]
        replacement = self.closest(missing, candidates)
        if not replacement:
            return None
        repaired = re.sub(rf"\b{re.escape(missing)}\b", replacement, sql, flags=re.IGNORECASE)
        return repaired if repaired != sql else None


class ValidatorRepair:
    TEMPLATE = """You are a SQLite expert. Fix the query using only the supplied schema.
Return SQL only.

Schema:
{schema}

Question: {question}
Bad SQL: {sql}
Runtime error: {error}
Fixed SQL:
"""

    def __init__(
        self,
        generator: SQLGenerator,
        executor: SQLExecutor,
        deterministic: DeterministicRepair,
        config: PipelineConfig,
    ):
        self.generator = generator
        self.executor = executor
        self.deterministic = deterministic
        self.config = config

    def validate(self, db_id: str, question: str, schema: str, sql: str) -> dict[str, Any]:
        current, history = clean_sql(sql), []
        status, rows, error = self.executor.execute(db_id, current)
        if status == "ok":
            return self._result("valid", current, rows, "direct", history)

        for attempt in range(self.config.max_deterministic_repairs):
            repaired = self.deterministic.repair(db_id, current, error)
            if not repaired:
                break
            history.append({"type": "deterministic", "attempt": attempt + 1, "error": error})
            current = clean_sql(repaired)
            status, rows, error = self.executor.execute(db_id, current)
            if status == "ok":
                return self._result("repaired", current, rows, "deterministic", history)

        if not self.config.use_llm_repair:
            return self._result("failed", current, None, "none", history, error)

        for attempt in range(self.config.max_llm_repairs):
            prompt = self.TEMPLATE.format(
                schema=schema[:6000], question=question, sql=current, error=error
            )
            current = self.generator.generate(prompt, self.config.repair_max_tokens)
            history.append({"type": "llm", "attempt": attempt + 1, "error": error})
            status, rows, error = self.executor.execute(db_id, current)
            if status == "ok":
                return self._result("repaired", current, rows, "llm", history)
            deterministic = self.deterministic.repair(db_id, current, error)
            if deterministic:
                current = clean_sql(deterministic)
                status, rows, error = self.executor.execute(db_id, current)
                if status == "ok":
                    return self._result("repaired", current, rows, "llm+deterministic", history)
        return self._result("failed", current, None, "failed", history, error)

    @staticmethod
    def _result(status, sql, rows, method, history, error=None) -> dict[str, Any]:
        return {
            "status": status,
            "final_sql": sql,
            "rows_count": len(rows) if rows else 0,
            "repair_method": method,
            "repair_history": history,
            "final_error": error,
        }
