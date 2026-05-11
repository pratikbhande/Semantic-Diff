import torch
from semantic_diff.analyzers.logit_divergence import compute_kl_divergence, compute_js_divergence, LogitDivergenceAnalyzer


def test_kl_divergence_identical():
    p = torch.softmax(torch.randn(100), dim=0)
    kl = compute_kl_divergence(p, p)
    assert abs(kl) < 1e-5


def test_kl_divergence_different():
    p = torch.softmax(torch.randn(100), dim=0)
    q = torch.softmax(torch.randn(100), dim=0)
    kl = compute_kl_divergence(p, q)
    assert kl >= 0


def test_js_divergence_bounded():
    p = torch.softmax(torch.randn(100), dim=0)
    q = torch.softmax(torch.randn(100), dim=0)
    js = compute_js_divergence(p, q)
    assert 0 <= js <= 1.0


def test_js_divergence_symmetric():
    p = torch.softmax(torch.randn(100), dim=0)
    q = torch.softmax(torch.randn(100), dim=0)
    assert abs(compute_js_divergence(p, q) - compute_js_divergence(q, p)) < 1e-5


def test_analyzer_mock():
    from tests.fixtures.mock_model import MockModel, MockTokenizer
    from semantic_diff.core.model_loader import LoadedModel
    base = LoadedModel(MockModel(), MockTokenizer(), "base", False, "base", 100, 0.0)
    ft = LoadedModel(MockModel(), MockTokenizer(), "ft", False, "ft", 100, 0.0)
    analyzer = LogitDivergenceAnalyzer()
    result = analyzer.analyze(base, ft)
    assert result.analyzer_name == "logit_divergence"
    assert result.status == "completed"
