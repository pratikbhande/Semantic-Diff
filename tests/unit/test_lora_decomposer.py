import os
import torch
from semantic_diff.analyzers.lora_decomposer import compute_effective_rank, LoRADecomposer


def test_effective_rank_identity():
    M = torch.eye(8)
    rank = compute_effective_rank(M)
    assert abs(rank - 8.0) < 0.5


def test_effective_rank_rank1():
    M = torch.randn(8, 1) @ torch.randn(1, 8)
    rank = compute_effective_rank(M)
    assert rank < 2.0


def test_effective_rank_zero():
    M = torch.zeros(8, 8)
    rank = compute_effective_rank(M)
    assert rank == 0.0


def test_analyzer_skips_without_path():
    analyzer = LoRADecomposer()
    result = analyzer.analyze(adapter_path=None)
    assert result.analyzer_name == "lora_decomposer"
    assert result.status == "skipped"


def test_analyzer_skips_nonexistent_path():
    analyzer = LoRADecomposer()
    result = analyzer.analyze(adapter_path="/nonexistent/path")
    assert result.status == "skipped"


def test_analyzer_with_real_adapter(tmp_path):
    try:
        from safetensors.torch import save_file
    except ImportError:
        import pytest
        pytest.skip("safetensors not installed")

    rank = 4
    hidden = 16
    A = torch.randn(rank, hidden)
    B = torch.randn(hidden, rank)
    save_file(
        {"layer.0.lora_A.weight": A, "layer.0.lora_B.weight": B},
        str(tmp_path / "adapter_model.safetensors"),
    )

    import json
    with open(tmp_path / "adapter_config.json", "w") as f:
        json.dump({"r": rank}, f)

    analyzer = LoRADecomposer()
    result = analyzer.analyze(adapter_path=str(tmp_path), configured_rank=rank)
    assert result.status == "completed"
    data = result.data
    assert "effective_rank_by_layer" in data
    assert "wasted_capacity_pct" in data
    assert len(data["effective_rank_by_layer"]) == 1
