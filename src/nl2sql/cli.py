"""Command-line interface for batch and single-question inference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import PipelineConfig, RuntimeConfig
from .data import load_json, load_spider
from .pipeline import build_pipeline


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="nl2sql", description="Run the Spider NL2SQL pipeline")
    root.add_argument("--spider-root", type=Path, required=True, help="Spider directory")
    root.add_argument("--model", default="XGenerationLab/XiYanSQL-QwenCoder-7B-2502")
    root.add_argument("--embed-model", default="intfloat/e5-small-v2")
    root.add_argument("--embed-device", default="cpu")
    root.add_argument("--no-4bit", action="store_true", help="Disable 4-bit model loading")
    root.add_argument("--no-llm-repair", action="store_true")
    subcommands = root.add_subparsers(dest="command", required=True)

    predict = subcommands.add_parser("predict", help="Generate predictions for a Spider JSON split")
    predict.add_argument("--input", type=Path, required=True)
    predict.add_argument("--output", type=Path, default=Path("outputs/predictions.sql"))
    predict.add_argument("--metadata", type=Path, default=Path("outputs/metadata.jsonl"))
    predict.add_argument("--limit", type=int)

    query = subcommands.add_parser("query", help="Generate SQL for one question")
    query.add_argument("--db-id", required=True)
    query.add_argument("--question", required=True)
    return root


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    runtime = RuntimeConfig(
        spider_root=args.spider_root,
        model_name=args.model,
        embed_model=args.embed_model,
        embed_device=args.embed_device,
        load_in_4bit=not args.no_4bit,
    )
    settings = PipelineConfig(use_llm_repair=not args.no_llm_repair)

    if args.command == "predict":
        examples, schemas, database_ids = load_spider(args.input, runtime.tables_path)
        pipeline = build_pipeline(runtime, schemas, database_ids, pipeline_config=settings)
        summary = pipeline.run_batch(examples, args.output, args.metadata, args.limit)
        print(json.dumps(summary, indent=2))
        return 0

    schemas = {row["db_id"]: row for row in load_json(runtime.tables_path)}
    if args.db_id not in schemas:
        raise SystemExit(f"Unknown database ID: {args.db_id}")
    pipeline = build_pipeline(runtime, schemas, [args.db_id], pipeline_config=settings)
    result = pipeline.run(args.question, args.db_id)
    print(result["final_sql"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
