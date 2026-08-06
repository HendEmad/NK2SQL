"""Schema documents, lexicons, and foreign-key graph construction."""

from __future__ import annotations

import sqlite3
from collections import deque
from pathlib import Path
from typing import Any

from .utils import tokenize


class SchemaStore:
    def __init__(self, schema_by_db: dict[str, dict], database_root: str | Path):
        self.schema_by_db = schema_by_db
        self.database_root = Path(database_root)
        self.docs_store: dict[str, dict[str, Any]] = {}
        self.lexicon_by_db: dict[str, set[str]] = {}
        self._ddl_cache: dict[str, str] = {}

    def load_ddl(self, db_id: str) -> str:
        if db_id in self._ddl_cache:
            return self._ddl_cache[db_id]
        folder = self.database_root / db_id
        for candidate in (folder / "schema.sql", folder / f"{db_id}.sql"):
            if candidate.is_file():
                ddl = candidate.read_text(encoding="utf-8").strip()
                self._ddl_cache[db_id] = ddl
                return ddl

        database = folder / f"{db_id}.sqlite"
        if not database.is_file():
            raise FileNotFoundError(f"No schema or SQLite database found for {db_id!r}")
        with sqlite3.connect(database) as connection:
            rows = connection.execute(
                "SELECT sql FROM sqlite_master WHERE type='table' AND sql IS NOT NULL"
            ).fetchall()
        ddl = "\n\n".join(row[0] for row in rows if row[0]).strip()
        self._ddl_cache[db_id] = ddl
        return ddl

    @staticmethod
    def edge_key(table_a: str, column_a: str, table_b: str, column_b: str) -> str:
        return " | ".join(sorted((f"{table_a}.{column_a}".lower(), f"{table_b}.{column_b}".lower())))

    def _build_documents(self, db_id: str) -> tuple[list[dict], dict, dict, dict]:
        schema = self.schema_by_db.get(db_id)
        if schema is None:
            raise KeyError(f"Unknown database ID: {db_id}")

        tables = schema["table_names_original"]
        columns = schema["column_names_original"]
        types = schema.get("column_types", [])
        columns_by_table = {index: [] for index in range(len(tables))}
        for index, (table_id, name) in enumerate(columns):
            if table_id >= 0:
                column_type = types[index] if index < len(types) else ""
                columns_by_table[table_id].append((name, column_type))

        primary_by_table = {index: [] for index in range(len(tables))}
        for column_index in schema.get("primary_keys", []):
            table_id, name = columns[column_index]
            if table_id >= 0:
                primary_by_table[table_id].append(name)

        foreign_by_table = {index: [] for index in range(len(tables))}
        graph = {table: [] for table in tables}
        edge_documents: list[dict] = []
        edge_map: dict[str, dict] = {}
        for left_index, right_index in schema.get("foreign_keys", []):
            left_table_id, left_column = columns[left_index]
            right_table_id, right_column = columns[right_index]
            if left_table_id < 0 or right_table_id < 0:
                continue
            left_table, right_table = tables[left_table_id], tables[right_table_id]
            edge = f"{left_table}.{left_column} = {right_table}.{right_column}"
            key = self.edge_key(left_table, left_column, right_table, right_column)
            foreign_by_table[left_table_id].append(edge)
            foreign_by_table[right_table_id].append(edge)
            graph[left_table].append((right_table, key))
            graph[right_table].append((left_table, key))
            document = {
                "type": "edge",
                "db_id": db_id,
                "edge_key": key,
                "tables": [left_table, right_table],
                "cols": [left_column, right_column],
                "text": (
                    f"Database: {db_id}\nType: EDGE\nEdge: {edge}\n"
                    f"Tables: {left_table}, {right_table}\n"
                    f"Columns: {left_column}, {right_column}\n"
                    "Note: This is a foreign-key join edge.\n"
                ),
            }
            edge_documents.append(document)
            edge_map[key] = document

        table_documents: list[dict] = []
        table_map: dict[str, dict] = {}
        for table_id, table in enumerate(tables):
            rendered_columns = ", ".join(
                f"{name}({kind})" if kind else name
                for name, kind in columns_by_table[table_id]
            ) or "None"
            primary_keys = ", ".join(primary_by_table[table_id]) or "None"
            foreign_keys = "\n".join(sorted(set(foreign_by_table[table_id]))) or "None"
            document = {
                "type": "table",
                "db_id": db_id,
                "table": table,
                "text": (
                    f"Database: {db_id}\nType: TABLE\nTable: {table}\n"
                    f"PrimaryKeys: {primary_keys}\nColumns: {rendered_columns}\n"
                    f"ForeignKeys:\n{foreign_keys}\n"
                ),
            }
            table_documents.append(document)
            table_map[table] = document

        return table_documents + edge_documents, table_map, edge_map, graph

    def ensure(self, db_id: str) -> dict[str, Any]:
        if db_id not in self.docs_store:
            docs, tables, edges, graph = self._build_documents(db_id)
            self.docs_store[db_id] = {
                "docs": docs,
                "table_doc": tables,
                "edge_doc": edges,
                "fk_graph": graph,
            }
        return self.docs_store[db_id]

    def warm(self, database_ids: list[str]) -> None:
        for db_id in database_ids:
            self.ensure(db_id)
            schema = self.schema_by_db[db_id]
            names = list(schema["table_names_original"])
            names += [name for table_id, name in schema["column_names_original"] if table_id >= 0]
            self.lexicon_by_db[db_id] = {token for name in names for token in tokenize(name)}

    def exact_name_hits(self, question: str, db_id: str) -> int:
        return len(set(tokenize(question)) & self.lexicon_by_db.get(db_id, set()))


class ForeignKeyBridge:
    def __init__(self, schema_store: SchemaStore):
        self.schema_store = schema_store

    @staticmethod
    def shortest_path(graph: dict, start: str, goal: str, max_hops: int) -> tuple[list, list]:
        if start == goal:
            return [start], []
        queue = deque([start])
        parent = {start: None}
        parent_edge = {start: None}
        depth = {start: 0}
        while queue:
            node = queue.popleft()
            if depth[node] >= max_hops:
                continue
            for neighbour, edge in graph.get(node, []):
                if neighbour in parent:
                    continue
                parent[neighbour], parent_edge[neighbour] = node, edge
                depth[neighbour] = depth[node] + 1
                if neighbour == goal:
                    path_tables, path_edges, current = [], [], goal
                    while current is not None:
                        path_tables.append(current)
                        if parent_edge[current] is not None:
                            path_edges.append(parent_edge[current])
                        current = parent[current]
                    return path_tables[::-1], path_edges[::-1]
                queue.append(neighbour)
        return [], []

    def expand(self, db_id: str, documents: list[dict], max_hops: int, max_tables: int) -> list[dict]:
        store = self.schema_store.ensure(db_id)
        seed_tables = {
            table
            for document in documents
            for table in (
                [document.get("table")] if document.get("type") == "table"
                else document.get("tables", [])
            )
            if table
        }
        connected_tables, connected_edges = set(seed_tables), set()
        seeds = sorted(seed_tables)
        for index, start in enumerate(seeds):
            for goal in seeds[index + 1 :]:
                tables, edges = self.shortest_path(store["fk_graph"], start, goal, max_hops)
                connected_tables.update(tables)
                connected_edges.update(edges)
        connected_tables = set(sorted(connected_tables)[:max_tables])

        output, seen = [], set()
        candidates = list(documents)
        candidates += [store["table_doc"][table] for table in sorted(connected_tables)]
        candidates += [store["edge_doc"][edge] for edge in sorted(connected_edges)]
        for document in candidates:
            key = (document["type"], document.get("table") or document.get("edge_key"))
            if key not in seen:
                output.append(document)
                seen.add(key)
        return output


def render_documents(documents: list[dict]) -> str:
    return "\n\n".join(document["text"].strip() for document in documents if document.get("text"))
