from semantic_diff.types import AnalyzerResult, DimensionScore, Insight
from semantic_diff.insights.confidence import compute_confidence, severity_from_magnitude
from semantic_diff.insights.rules import (
    rule_capability_regression,
    rule_capability_gain,
    rule_weight_concentration,
    rule_lora_waste,
    rule_attention_specialization,
    rule_capability_tradeoff,
)
from semantic_diff.insights.engine import InsightEngine


def _dim_score(dim: str, delta: float, sig: str = "significant") -> DimensionScore:
    base = 0.5
    return DimensionScore(
        dimension=dim, base_score=base, finetuned_score=base + delta,
        delta=delta, delta_pct=delta / base * 100 if base else 0,
        direction="gained" if delta > 0 else ("lost" if delta < 0 else "neutral"),
        significance=sig, confidence_interval=(delta - 0.02, delta + 0.02),
        probe_count=10, base_responses=[], finetuned_responses=[],
    )


def _ar(name: str, data: dict, status: str = "completed") -> AnalyzerResult:
    return AnalyzerResult(analyzer_name=name, status=status, runtime_seconds=1.0, data=data)


# --- confidence ---

def test_confidence_all_agree():
    ar = _ar("test", {})
    c = compute_confidence("claim", [ar], agreement_count=1, total_sources=1)
    assert c == 1.0


def test_confidence_no_sources():
    c = compute_confidence("claim", [], agreement_count=0, total_sources=0)
    assert c == 0.0


def test_confidence_partial():
    ar1 = _ar("a", {})
    ar2 = _ar("b", {}, status="skipped")
    c = compute_confidence("claim", [ar1, ar2], agreement_count=1, total_sources=2)
    assert 0.0 < c < 1.0


# --- severity ---

def test_severity_critical():
    assert severity_from_magnitude(0.2) == "critical"


def test_severity_notable():
    assert severity_from_magnitude(0.1) == "notable"


def test_severity_informational():
    assert severity_from_magnitude(0.01) == "informational"


# --- rules ---

def test_rule_regression_triggers():
    scores = [_dim_score("code", -0.1, "major")]
    results = {"probes": _ar("probes", {})}
    insights = rule_capability_regression(scores, results)
    assert len(insights) == 1
    assert "regressed" in insights[0].claim
    assert insights[0].category == "capability_regression"


def test_rule_regression_skips_small():
    scores = [_dim_score("code", -0.02, "negligible")]
    insights = rule_capability_regression(scores, {})
    assert len(insights) == 0


def test_rule_gain_triggers():
    scores = [_dim_score("code", 0.1, "significant")]
    insights = rule_capability_gain(scores, {"p": _ar("p", {})})
    assert len(insights) == 1
    assert "improved" in insights[0].claim


def test_rule_weight_concentration():
    deltas = [
        {"layer_name": "layer.0", "l2_norm_delta": 10.0},
        {"layer_name": "layer.1", "l2_norm_delta": 8.0},
        {"layer_name": "layer.2", "l2_norm_delta": 7.0},
        {"layer_name": "layer.3", "l2_norm_delta": 0.5},
        {"layer_name": "layer.4", "l2_norm_delta": 0.3},
    ]
    results = {"weight_diff": _ar("weight_diff", {"weight_deltas": deltas})}
    insights = rule_weight_concentration(results)
    assert len(insights) == 1
    assert "concentrated" in insights[0].claim


def test_rule_lora_waste():
    results = {"lora_decomposer": _ar("lora_decomposer", {
        "wasted_capacity_pct": 70.0, "configured_rank": 16,
    })}
    insights = rule_lora_waste(results)
    assert len(insights) == 1
    assert "wastes" in insights[0].claim


def test_rule_lora_waste_low():
    results = {"lora_decomposer": _ar("lora_decomposer", {
        "wasted_capacity_pct": 20.0, "configured_rank": 16,
    })}
    insights = rule_lora_waste(results)
    assert len(insights) == 0


def test_rule_attention_specialization():
    heads = [(i, j) for i in range(3) for j in range(4)]
    results = {"attention_entropy": _ar("attention_entropy", {
        "specialized_heads": heads, "generalized_heads": [],
    })}
    insights = rule_attention_specialization(results)
    assert len(insights) >= 1


def test_rule_capability_tradeoff():
    results = {"capability_transfer": _ar("capability_transfer", {
        "anti_correlated_pairs": [("code", "safety")],
    })}
    insights = rule_capability_tradeoff(results)
    assert len(insights) == 1
    assert "tradeoff" in insights[0].claim.lower()


# --- engine ---

def test_engine_generates_insights():
    scores = [_dim_score("code", -0.15, "major"), _dim_score("reasoning", 0.1, "significant")]
    results = {"probes": _ar("probes", {})}
    engine = InsightEngine()
    insights = engine.generate(scores, results)
    assert len(insights) >= 2


def test_engine_sorts_by_severity():
    scores = [
        _dim_score("code", -0.2, "major"),
        _dim_score("reasoning", 0.1, "significant"),
    ]
    results = {"probes": _ar("probes", {})}
    engine = InsightEngine()
    insights = engine.generate(scores, results)
    severities = [i.severity for i in insights]
    order = {"critical": 0, "notable": 1, "informational": 2}
    for i in range(len(severities) - 1):
        assert order.get(severities[i], 3) <= order.get(severities[i + 1], 3)


def test_engine_empty_input():
    engine = InsightEngine()
    insights = engine.generate([], {})
    assert insights == []


def test_engine_custom_rules():
    def my_rule(analyzer_results):
        return [Insight(
            claim="custom", confidence=1.0, evidence=[],
            actionability="n/a", severity="informational", category="custom",
        )]

    engine = InsightEngine(rules=[my_rule])
    insights = engine.generate([], {})
    assert len(insights) == 1
    assert insights[0].claim == "custom"
