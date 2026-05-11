from semantic_diff.core.auto_scorer import AutoScorer

def test_exact_match():
    scorer = AutoScorer()
    assert scorer.score_exact_match("Paris", "Paris") == 1.0
    assert scorer.score_exact_match("London", "Paris") == 0.0

def test_json_validity():
    scorer = AutoScorer()
    assert scorer.score_json_validity('{"a": 1}', {"a": "integer"}) == 1.0
    assert scorer.score_json_validity('invalid json', {}) == 0.0
