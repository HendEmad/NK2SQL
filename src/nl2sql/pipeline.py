"""Pipeline composition and orchestration."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from tqdm import tqdm

from .agents import (
    DeterministicRepair,
    ShapeChecker,
    SQLExecutor,
    SQLGenerator,
    ValidatorRepair,
)
from .config import PipelineConfig, RouterConfig, RuntimeConfig
from .retrieval import HybridRetriever, RetrievalRouter
from .schema import ForeignKeyBridge, SchemaStore
from .utils import clean_sql


@dataclass
class TraceEvent:
    stage: str
    detail: dict[str, Any] = field(default_factory=dict)


class NL2SQLPipeline:
    def __init__(
        self,
        router: RetrievalRouter,
        generator: SQLGenerator,
        shape_checker: ShapeChecker,
        validator: ValidatorRepair,
        config: PipelineConfig,
    ):
        self.router = router
        self.generator = generator
        self.shape_checker = shape_checker
        self.validator = validator
        self.config = config

    def run(self, question: str, db_id: str) -> dict[str, Any]:
        trace: list[TraceEvent] = []
        context = self.router.context(question, db_id)
        trace.append(TraceEvent("retrieval", {"mode": context["mode"], **context["debug"]}))

        prompt = self.generator.prompt(question, context["schema"])
        sql = clean_sql(self.generator.generate(prompt, self.config.generation_max_tokens))
        trace.append(TraceEvent("generation", {"sql": sql}))

        issues, expected, actual = [], {}, {}
        if self.config.use_shape_audit:
            issues, expected, actual = self.shape_checker.validate(question, sql)
            trace.append(TraceEvent("shape_audit", {"issues": issues, "actual": actual}))
            if self.config.use_shape_reprompt:
                for _ in range(self.config.max_shape_reprompts):
                    if not issues:
                        break
                    constraints = self.shape_checker.constraints(issues, expected)
                    candidate = self.generator.generate(
                        self.generator.prompt(question, context["schema"], constraints),
                        self.config.generation_max_tokens,
                    )
                    candidate_issues, candidate_expected, candidate_actual = self.shape_checker.validate(
                        question, candidate
                    )
                    trace.append(
                        TraceEvent(
                            "shape_reprompt",
                            {"sql": candidate, "issues": candidate_issues, "actual": candidate_actual},
                        )
                    )
                    if len(candidate_issues) < len(issues):
                        sql, issues, expected, actual = (
                            candidate,
                            candidate_issues,
                            candidate_expected,
                            candidate_actual,
                        )

        validation = self.validator.validate(db_id, question, context["schema"], sql)
        trace.append(
            TraceEvent(
                "validation",
                {
                    "status": validation["status"],
                    "method": validation["repair_method"],
                    "error": validation["final_error"],
                },
            )
        )
        return {
            **validation,
            "question": question,
            "db_id": db_id,
            "router_mode": context["mode"],
            "shape_issues": issues,
            "trace": [asdict(event) for event in trace],
        }

    def run_batch(
        self,
        examples: Iterable[dict],
        predictions_path: str | Path,
        metadata_path: str | Path | None = None,
        limit: int | None = None,
    ) -> dict[str, dict[str, int]]:
        selected = list(examples)
        if limit is not None:
            selected = selected[:limit]
        predictions, metadata = [], []
        status_counts, repair_counts, router_counts = Counter(), Counter(), Counter()
        for example in tqdm(selected, desc="NL2SQL inference"):
            try:
                result = self.run(example["question"], example["db_id"])
            except Exception as error:  # noqa: BLE001 - preserve benchmark row alignment
                result = {
                    "question": example["question"],
                    "db_id": example["db_id"],
                    "final_sql": "SELECT 1",
                    "status": "failed_exception",
                    "repair_method": "none",
                    "router_mode": "unknown",
                    "shape_issues": [],
                    "final_error": str(error),
                    "trace": [],
                }
            predictions.append(result["final_sql"] or "SELECT 1")
            metadata.append(result)
            status_counts[result["status"]] += 1
            repair_counts[result["repair_method"]] += 1
            router_counts[result["router_mode"]] += 1

        prediction_file = Path(predictions_path)
        prediction_file.parent.mkdir(parents=True, exist_ok=True)
        prediction_file.write_text("\n".join(predictions) + "\n", encoding="utf-8")
        if metadata_path:
            metadata_file = Path(metadata_path)
            metadata_file.parent.mkdir(parents=True, exist_ok=True)
            metadata_file.write_text(
                "\n".join(json.dumps(row, ensure_ascii=False) for row in metadata) + "\n",
                encoding="utf-8",
            )
        return {
            "status": dict(status_counts),
            "repair_methods": dict(repair_counts),
            "router_modes": dict(router_counts),
        }


def build_pipeline(
    runtime: RuntimeConfig,
    schema_by_db: dict[str, dict],
    database_ids: list[str],
    router_config: RouterConfig | None = None,
    pipeline_config: PipelineConfig | None = None,
) -> NL2SQLPipeline:
    """Construct, index, and load a production pipeline."""

    runtime.validate()
    router_settings = router_config or RouterConfig()
    pipeline_settings = pipeline_config or PipelineConfig()
    schema_store = SchemaStore(schema_by_db, runtime.database_root)
    schema_store.warm(database_ids)
    retriever = HybridRetriever(schema_store, runtime.embed_model, runtime.embed_device)
    retriever.build(database_ids)
    router = RetrievalRouter(
        schema_store,
        retriever,
        ForeignKeyBridge(schema_store),
        router_settings,
        pipeline_settings,
    )
    generator = SQLGenerator(runtime.model_name, runtime.load_in_4bit)
    generator.load()
    executor = SQLExecutor(runtime.database_root)
    validator = ValidatorRepair(
        generator,
        executor,
        DeterministicRepair(schema_by_db),
        pipeline_settings,
    )
    return NL2SQLPipeline(router, generator, ShapeChecker(), validator, pipeline_settings)
