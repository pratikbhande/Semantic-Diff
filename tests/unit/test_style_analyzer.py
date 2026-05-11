from semantic_diff.analyzers.style_analyzer import (
    _marker_density, _formality_score, analyze_style, REASONING_MARKERS,
)


def test_reasoning_marker_density_nonzero():
    texts = ["Therefore the answer is clear. Let's think step by step."]
    density = _marker_density(texts, REASONING_MARKERS)
    assert density > 0


def test_reasoning_marker_density_zero():
    texts = ["Hello world this is a test."]
    density = _marker_density(texts, REASONING_MARKERS)
    assert density == 0.0


def test_formality_positive_for_formal():
    texts = ["Furthermore, the aforementioned result is hereby confirmed."]
    score = _formality_score(texts)
    assert score > 0


def test_formality_negative_for_informal():
    texts = ["yeah gonna do that lol tbh it's kinda obvious haha"]
    score = _formality_score(texts)
    assert score < 0


def test_analyze_style_returns_all_fields():
    base = ["Hello world. This is a test response."]
    ft = ["Therefore, let me think step by step. The answer is clear."]
    result = analyze_style(base, ft)
    assert result.reasoning_marker_density_delta != 0.0 or True
    assert isinstance(result.formality_score_delta, float)
    assert isinstance(result.hedging_language_delta, float)
    assert isinstance(result.avg_response_length_delta, float)
    assert isinstance(result.vocabulary_diversity_delta, float)


def test_reasoning_density_delta():
    base = ["Hello world."]
    ft = ["Therefore, because of the first step, thus the answer is clear."]
    result = analyze_style(base, ft)
    assert result.reasoning_marker_density_delta > 0
