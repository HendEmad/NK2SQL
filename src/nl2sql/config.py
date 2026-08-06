"""Typed configuration for the NL2SQL pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RuntimeConfig:
    """Filesystem and model settings required to construct a pipeline."""

    spider_root: Path
    model_name: str = "XGenerationLab/XiYanSQL-QwenCoder-7B-2502"
    embed_model: str = "intfloat/e5-small-v2"
    embed_device: str = "cpu"
    load_in_4bit: bool = True

    @property
    def tables_path(self) -> Path:
        return self.spider_root / "tables.json"

    @property
    def database_root(self) -> Path:
        return self.spider_root / "database"

    def validate(self) -> None:
        missing = [path for path in (self.tables_path, self.database_root) if not path.exists()]
        if missing:
            paths = ", ".join(str(path) for path in missing)
            raise FileNotFoundError(f"Spider files not found: {paths}")


@dataclass(frozen=True)
class RouterConfig:
    topk_bm25: int = 6
    topk_embed: int = 6
    lexical_hit_threshold: int = 1
    bm25_gap_threshold: float = 0.15
    bm25_min_score: float = 0.1
    embedding_min_score: float = 0.55
    embedding_gap_threshold: float = 0.03
    embedding_min_overlap: int = 1
    fk_max_hops: int = 4
    fk_max_tables: int = 14


@dataclass(frozen=True)
class PipelineConfig:
    use_join_hints: bool = True
    use_shape_audit: bool = True
    use_shape_reprompt: bool = True
    max_shape_reprompts: int = 1
    max_deterministic_repairs: int = 1
    use_llm_repair: bool = True
    max_llm_repairs: int = 2
    generation_max_tokens: int = 512
    repair_max_tokens: int = 256
    verbose: bool = False
