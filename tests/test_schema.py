from nl2sql.schema import ForeignKeyBridge, SchemaStore

SCHEMA = {
    "db": {
        "db_id": "db",
        "table_names_original": ["authors", "books"],
        "column_names_original": [
            [-1, "*"],
            [0, "id"],
            [0, "name"],
            [1, "id"],
            [1, "author_id"],
        ],
        "column_types": ["text", "number", "text", "number", "number"],
        "primary_keys": [1, 3],
        "foreign_keys": [[4, 1]],
    }
}


def test_schema_store_builds_table_and_edge_documents(tmp_path):
    store = SchemaStore(SCHEMA, tmp_path)
    data = store.ensure("db")
    assert len(data["table_doc"]) == 2
    assert len(data["edge_doc"]) == 1
    assert data["fk_graph"]["authors"][0][0] == "books"


def test_fk_bridge_includes_join_edge(tmp_path):
    store = SchemaStore(SCHEMA, tmp_path)
    data = store.ensure("db")
    documents = [data["table_doc"]["authors"], data["table_doc"]["books"]]
    expanded = ForeignKeyBridge(store).expand("db", documents, max_hops=2, max_tables=5)
    assert any(document["type"] == "edge" for document in expanded)
