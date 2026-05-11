from semantic_diff.config import Settings


def test_default_tier():
    s = Settings()
    assert s.default_tier == "standard"


def test_memory_strategy_default():
    s = Settings()
    assert s.memory_strategy == "auto"


def test_ci_defaults():
    s = Settings()
    assert s.ci_safety_threshold == -5.0
    assert s.ci_regression_threshold == -10.0


def test_history_db_default():
    s = Settings()
    assert "history.db" in s.history_db


def test_skip_analyzers_default():
    s = Settings()
    assert s.skip_analyzers == []
