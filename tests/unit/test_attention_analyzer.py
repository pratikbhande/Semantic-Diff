import torch
from semantic_diff.analyzers.attention_analyzer import compute_head_entropy, AttentionEntropyAnalyzer


def test_head_entropy_uniform():
    uniform = torch.ones(100) / 100
    entropy = compute_head_entropy(uniform)
    assert entropy > 0


def test_head_entropy_peaked():
    peaked = torch.zeros(100)
    peaked[0] = 1.0
    entropy = compute_head_entropy(peaked)
    assert entropy < 0.01


def test_head_entropy_increases_with_uniformity():
    peaked = torch.zeros(100)
    peaked[0] = 1.0
    uniform = torch.ones(100) / 100
    assert compute_head_entropy(uniform) > compute_head_entropy(peaked)


def test_analyzer_mock():
    from tests.fixtures.mock_model import MockModel, MockTokenizer
    from semantic_diff.core.model_loader import LoadedModel

    base = LoadedModel(MockModel(), MockTokenizer(), "base", False, "base", 100, 0.0)
    ft = LoadedModel(MockModel(), MockTokenizer(), "ft", False, "ft", 100, 0.0)
    analyzer = AttentionEntropyAnalyzer()
    result = analyzer.analyze(base, ft, num_inputs=3)
    assert result.analyzer_name == "attention_entropy"
    assert result.status == "completed"
    assert "entropy_by_layer_head" in result.data
    assert "specialized_heads" in result.data
    assert "generalized_heads" in result.data
