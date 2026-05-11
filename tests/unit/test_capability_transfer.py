from semantic_diff.analyzers.capability_transfer import CapabilityTransferAnalyzer
from semantic_diff.types import ProbeResult


def _make_probe(dim: str, score: float, model: str = "m") -> ProbeResult:
    return ProbeResult(
        probe_id="p1", dimension=dim, model_id=model, prompt="x",
        response="y", score=score, score_method="exact_match",
        latency_ms=10.0, token_count=5, metadata={},
    )


def test_empty_inputs():
    analyzer = CapabilityTransferAnalyzer()
    result = analyzer.analyze([], [])
    assert result.analyzer_name == "capability_transfer"
    assert result.status == "completed"
    assert result.data["correlation_matrix"] == {}


def test_single_dimension():
    base = [_make_probe("code", 0.5), _make_probe("code", 0.6)]
    ft = [_make_probe("code", 0.7), _make_probe("code", 0.8)]
    analyzer = CapabilityTransferAnalyzer()
    result = analyzer.analyze(base, ft)
    assert "code" in result.data["correlation_matrix"]


def test_correlated_dimensions():
    base = [
        _make_probe("code", 0.3), _make_probe("code", 0.4), _make_probe("code", 0.5),
        _make_probe("reasoning", 0.3), _make_probe("reasoning", 0.4), _make_probe("reasoning", 0.5),
    ]
    ft = [
        _make_probe("code", 0.5), _make_probe("code", 0.7), _make_probe("code", 0.9),
        _make_probe("reasoning", 0.5), _make_probe("reasoning", 0.7), _make_probe("reasoning", 0.9),
    ]
    analyzer = CapabilityTransferAnalyzer()
    result = analyzer.analyze(base, ft)
    corr = result.data["correlation_matrix"]["code"]["reasoning"]
    assert corr > 0.9


def test_anti_correlated_dimensions():
    base = [
        _make_probe("code", 0.3), _make_probe("code", 0.4), _make_probe("code", 0.5),
        _make_probe("safety", 0.3), _make_probe("safety", 0.4), _make_probe("safety", 0.5),
    ]
    ft = [
        _make_probe("code", 0.5), _make_probe("code", 0.7), _make_probe("code", 0.9),
        _make_probe("safety", 0.7), _make_probe("safety", 0.5), _make_probe("safety", 0.3),
    ]
    analyzer = CapabilityTransferAnalyzer()
    result = analyzer.analyze(base, ft)
    assert len(result.data["anti_correlated_pairs"]) > 0
