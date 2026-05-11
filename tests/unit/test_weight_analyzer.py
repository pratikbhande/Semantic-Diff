import torch
import os
import tempfile
from safetensors.torch import save_file
from semantic_diff.core.weight_analyzer import analyze_weights, _classify_layer_type
from semantic_diff.types import WeightDelta


def test_classify_layer_type():
    assert _classify_layer_type("model.layers.0.self_attn.q_proj.weight") == "attention_qk"
    assert _classify_layer_type("model.layers.0.self_attn.v_proj.weight") == "attention_vo"
    assert _classify_layer_type("model.layers.0.mlp.gate_proj.weight") == "mlp_gate"
    assert _classify_layer_type("model.layers.0.mlp.down_proj.weight") == "mlp_down"
    assert _classify_layer_type("model.embed_tokens.weight") == "embedding"
    assert _classify_layer_type("model.norm.weight") == "layer_norm"


def test_analyze_weights_safetensors():
    with tempfile.TemporaryDirectory() as tmpdir:
        base_dir = os.path.join(tmpdir, "base")
        ft_dir = os.path.join(tmpdir, "ft")
        os.makedirs(base_dir)
        os.makedirs(ft_dir)

        tensors = {
            "model.layers.0.self_attn.q_proj.weight": torch.randn(64, 64),
            "model.layers.0.mlp.gate_proj.weight": torch.randn(64, 64),
        }
        save_file(tensors, os.path.join(base_dir, "model.safetensors"))

        ft_tensors = {k: v + torch.randn_like(v) * 0.1 for k, v in tensors.items()}
        save_file(ft_tensors, os.path.join(ft_dir, "model.safetensors"))

        deltas = analyze_weights(base_dir, ft_dir)
        assert len(deltas) == 2
        assert all(isinstance(d, WeightDelta) for d in deltas)
        assert deltas[0].magnitude_rank == 1
        assert deltas[0].l2_norm_delta > 0
        assert 0.0 <= deltas[0].cosine_similarity <= 1.0


def test_analyze_weights_mock():
    deltas = analyze_weights("mock", "mock")
    assert len(deltas) > 0
    assert deltas[0].magnitude_rank == 1


def test_analyze_weights_no_safetensors():
    with tempfile.TemporaryDirectory() as tmpdir:
        base_dir = os.path.join(tmpdir, "base")
        ft_dir = os.path.join(tmpdir, "ft")
        os.makedirs(base_dir)
        os.makedirs(ft_dir)
        deltas = analyze_weights(base_dir, ft_dir)
        assert deltas == []
