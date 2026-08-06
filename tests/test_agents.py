import sqlite3

from nl2sql.agents import DeterministicRepair, ShapeChecker, SQLExecutor

SCHEMAS = {
    "music": {
        "table_names_original": ["singer"],
        "column_names_original": [[-1, "*"], [0, "Singer_ID"], [0, "Name"]],
    }
}


def test_shape_checker_detects_count_query():
    checker = ShapeChecker()
    issues, _, _ = checker.validate("How many singers are there?", "SELECT Name FROM singer")
    assert "missing_aggregation" in issues
    assert checker.validate("How many singers are there?", "SELECT COUNT(*) FROM singer")[0] == []


def test_deterministic_repair_fixes_close_column_name():
    repair = DeterministicRepair(SCHEMAS)
    fixed = repair.repair("music", "SELECT Singr_ID FROM singer", "no such column: Singr_ID")
    assert fixed == "SELECT Singer_ID FROM singer"


def test_executor_allows_select_and_rejects_mutation(tmp_path):
    database_dir = tmp_path / "music"
    database_dir.mkdir()
    database_path = database_dir / "music.sqlite"
    with sqlite3.connect(database_path) as connection:
        connection.execute("CREATE TABLE singer (name TEXT)")
        connection.execute("INSERT INTO singer VALUES ('Ada')")

    executor = SQLExecutor(tmp_path)
    assert executor.execute("music", "SELECT name FROM singer")[:2] == ("ok", [("Ada",)])
    assert executor.execute("music", "DELETE FROM singer")[0] == "error"
