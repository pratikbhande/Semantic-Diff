import torch
from semantic_diff.analyzers.activation_fingerprinter import compute_linear_cka, ActivationFingerprinter


def test_cka_identical():
    X = torch.randn(20, 64)
    assert compute_linear_cka(X, X) > 0.99


def test_cka_orthogonal():
    X = torch.randn(20, 64)
    Y = torch.randn(20, 64)
    cka = compute_linear_cka(X, Y)
    assert 0.0 <= cka <= 1.0


def test_cka_zero_input():
    X = torch.zeros(20, 64)
    Y = torch.randn(20, 64)
    assert compute_linear_cka(X, Y) == 0.0


def test_analyzer_mock():
    from tests.fixtures.mock_model import MockModel, MockTokenizer
    from semantic_diff.core.model_loader import LoadedModel

    base = LoadedModel(MockModel(), MockTokenizer(), "base", False, "base", 100, 0.0)
    ft = LoadedModel(MockModel(), MockTokenizer(), "ft", False, "ft", 100, 0.0)
    analyzer = ActivationFingerprinter()
    result = analyzer.analyze(base, ft, num_inputs=3)
    assert result.analyzer_name == "activation_fingerprinter"
    assert result.status == "completed"
    assert "cka_by_layer" in result.data
    assert len(result.data["cka_by_layer"]) > 0


def test_analyzer_drift_magnitude():
    from tests.fixtures.mock_model import MockModel, MockTokenizer
    from semantic_diff.core.model_loader import LoadedModel

    base = LoadedModel(MockModel(), MockTokenizer(), "base", False, "base", 100, 0.0)
    ft = LoadedModel(MockModel(), MockTokenizer(), "ft", False, "ft", 100, 0.0)
    analyzer = ActivationFingerprinter()
    result = analyzer.analyze(base, ft, num_inputs=3)
    for mag in result.data["drift_magnitude_by_layer"]:
        assert mag >= 0.0
