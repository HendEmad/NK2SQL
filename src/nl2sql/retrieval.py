"""Hybrid BM25 and dense schema retrieval with routing."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi

from .config import PipelineConfig, RouterConfig
from .schema import ForeignKeyBridge, SchemaStore, render_documents
from .utils import e5_passage, e5_query, score_gap_ratio, tokenize


def document_tokens(document: dict) -> set[str]:
    tokens: set[str] = set()
    if document.get("type") == "table":
        tokens.update(tokenize(document.get("table", "")))
        for line in document.get("text", "").splitlines():
            if line.lower().startswith("columns:"):
                for piece in line.split(":", 1)[1].split(","):
                    tokens.update(tokenize(re.sub(r"\(.*?\)", "", piece)))
    else:
        for value in document.get("tables", []) + document.get("cols", []):
            tokens.update(tokenize(value))
    return tokens


def overlap_count(question: str, document: dict) -> int:
    return len(set(tokenize(question)) & document_tokens(document))


def rerank(question: str, hits: list[tuple[float, dict]], weight: float) -> list[tuple[float, dict]]:
    ranked = [(float(score) + weight * overlap_count(question, doc), doc) for score, doc in hits]
    return sorted(ranked, key=lambda item: item[0], reverse=True)


class HybridRetriever:
    """Builds one lightweight lexical and one dense index per database."""

    def __init__(self, schema_store: SchemaStore, model_name: str, device: str = "cpu"):
        self.schema_store = schema_store
        self.model_name = model_name
        self.device = device
        self._embedder = None
        self.bm25: dict[str, dict[str, Any]] = {}
        self.dense: dict[str, dict[str, Any]] = {}

    @property
    def embedder(self):
        if self._embedder is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as error:
                raise RuntimeError(
                    "Dense retrieval requires the 'models' extra: pip install -e '.[models]'"
                ) from error
            self._embedder = SentenceTransformer(self.model_name, device=self.device)
        return self._embedder

    def build(self, database_ids: list[str]) -> None:
        try:
            import faiss
        except ImportError as error:
            raise RuntimeError(
                "Dense retrieval requires the 'models' extra: pip install -e '.[models]'"
            ) from error

        for db_id in database_ids:
            documents = self.schema_store.ensure(db_id)["docs"]
            tokenized = [tokenize(document["text"]) for document in documents]
            self.bm25[db_id] = {
                "index": BM25Okapi(tokenized) if documents else None,
                "docs": documents,
            }
            if not documents:
                self.dense[db_id] = {"index": None, "docs": []}
                continue
            vectors = self.embedder.encode(
                [e5_passage(document["text"]) for document in documents],
                normalize_embeddings=True,
                show_progress_bar=False,
            ).astype("float32")
            index = faiss.IndexFlatIP(vectors.shape[1])
            index.add(vectors)
            self.dense[db_id] = {"index": index, "docs": documents}

    def retrieve_bm25(self, db_id: str, question: str, top_k: int) -> list[tuple[float, dict]]:
        entry = self.bm25.get(db_id)
        if not entry or entry["index"] is None or not tokenize(question):
            return []
        scores = entry["index"].get_scores(tokenize(question))
        indices = np.argsort(scores)[::-1][:top_k]
        return rerank(
            question,
            [(float(scores[index]), entry["docs"][int(index)]) for index in indices],
            0.20,
        )

    def retrieve_dense(self, db_id: str, question: str, top_k: int) -> list[tuple[float, dict]]:
        entry = self.dense.get(db_id)
        if not entry or entry["index"] is None:
            return []
        vector = self.embedder.encode(
            [e5_query(question)], normalize_embeddings=True, show_progress_bar=False
        ).astype("float32")
        scores, indices = entry["index"].search(vector, top_k)
        hits = [
            (float(score), entry["docs"][int(index)])
            for score, index in zip(scores[0], indices[0])
            if index >= 0
        ]
        return rerank(question, hits, 0.12)


class RetrievalRouter:
    def __init__(
        self,
        schema_store: SchemaStore,
        retriever: HybridRetriever,
        bridge: ForeignKeyBridge,
        router_config: RouterConfig,
        pipeline_config: PipelineConfig,
    ):
        self.schema_store = schema_store
        self.retriever = retriever
        self.bridge = bridge
        self.config = router_config
        self.pipeline_config = pipeline_config

    def choose_mode(self, question: str, db_id: str) -> tuple[str, dict]:
        lexical_hits = self.schema_store.exact_name_hits(question, db_id)
        bm25 = self.retriever.retrieve_bm25(db_id, question, self.config.topk_bm25)
        best = bm25[0][0] if bm25 else 0.0
        second = bm25[1][0] if len(bm25) > 1 else 0.0
        gap = score_gap_ratio(best, second)
        debug = {"lexical_hits": lexical_hits, "bm25_best": best, "bm25_gap_ratio": gap}

        if lexical_hits >= self.config.lexical_hit_threshold and best >= self.config.bm25_min_score:
            return "bm25", {**debug, "reason": "lexical_match"}
        if best >= self.config.bm25_min_score and gap >= self.config.bm25_gap_threshold:
            return "bm25", {**debug, "reason": "bm25_confidence_gap"}

        dense = self.retriever.retrieve_dense(db_id, question, self.config.topk_embed)
        dense_best = dense[0][0] if dense else -1.0
        dense_second = dense[1][0] if len(dense) > 1 else -1.0
        dense_gap = dense_best - dense_second if len(dense) > 1 else dense_best
        overlap = overlap_count(question, dense[0][1]) if dense else 0
        debug.update({"dense_best": dense_best, "dense_gap": dense_gap, "dense_overlap": overlap})
        if (
            dense_best >= self.config.embedding_min_score
            and dense_gap >= self.config.embedding_gap_threshold
            and overlap >= self.config.embedding_min_overlap
        ):
            return "dense", {**debug, "reason": "dense_confidence"}
        return "full", {**debug, "reason": "full_schema_fallback"}

    def context(self, question: str, db_id: str) -> dict:
        mode, debug = self.choose_mode(question, db_id)
        if mode == "full":
            return {"mode": mode, "schema": self.schema_store.load_ddl(db_id), "debug": debug}
        hits = (
            self.retriever.retrieve_bm25(db_id, question, self.config.topk_bm25)
            if mode == "bm25"
            else self.retriever.retrieve_dense(db_id, question, self.config.topk_embed)
        )
        if not hits:
            return {
                "mode": "full",
                "schema": self.schema_store.load_ddl(db_id),
                "debug": {**debug, "reason": "empty_retrieval_fallback"},
            }
        documents = self.bridge.expand(
            db_id,
            [document for _, document in hits],
            self.config.fk_max_hops,
            self.config.fk_max_tables,
        )
        schema = render_documents(documents)
        if self.pipeline_config.use_join_hints:
            edges = [
                match.group(1).strip()
                for document in documents
                if document.get("type") == "edge"
                and (match := re.search(r"Edge:\s*(.+)", document.get("text", "")))
            ][:10]
            if edges:
                schema += "\n\nJoin hints (foreign-key edges):\n- " + "\n- ".join(dict.fromkeys(edges))
        return {"mode": f"{mode}_fkpath", "schema": schema, "debug": debug}
