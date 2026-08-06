from nl2sql.utils import clean_sql, score_gap_ratio, tokenize


def test_clean_sql_removes_model_wrappers_and_extra_statements():
    assert clean_sql("```sql\nSELECT *\nFROM users; DROP TABLE users;\n```") == "SELECT * FROM users"


def test_tokenize_normalizes_schema_names():
    assert tokenize("Singer_ID and Name") == ["singer_id", "and", "name"]


def test_gap_ratio_is_safe_for_zero_scores():
    assert score_gap_ratio(0, 0) == 0

