import os
import glob
import torch
import torch.nn.functional as F
import structlog
from semantic_diff.types import WeightDelta

logger = structlog.get_logger()


def _classify_layer_type(param_name: str) -> str:
    if "q_proj" in param_name or "k_proj" in param_name:
        return "attention_qk"
    if "v_proj" in param_name or "o_proj" in param_name:
        return "attention_vo"
    if "gate_proj" in param_name or "up_proj" in param_name:
        return "mlp_gate"
    if "down_proj" in param_name:
        return "mlp_down"
    if "embed_tokens" in param_name:
        return "embedding"
    if "norm" in param_name:
        return "layer_norm"
    return "other"


def _resolve_model_path(model_spec: str) -> str | None:
    if os.path.isdir(model_spec):
        return model_spec
    try:
        from huggingface_hub import snapshot_download
        path = snapshot_download(model_spec, local_files_only=True)
        return path
    except Exception:
        pass
    try:
        from transformers.utils import TRANSFORMERS_CACHE
        from pathlib import Path
        cache_dir = Path(TRANSFORMERS_CACHE)
        model_dir = cache_dir / f"models--{model_spec.replace('/', '--')}"
        snapshot_dir = model_dir / "snapshots"
        if snapshot_dir.exists():
            snapshots = sorted(snapshot_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)
            if snapshots:
                return str(snapshots[0])
    except Exception:
        pass
    return None


def _find_safetensor_files(model_path: str) -> list[str]:
    patterns = [
        os.path.join(model_path, "*.safetensors"),
        os.path.join(model_path, "**", "*.safetensors"),
    ]
    files = []
    for pat in patterns:
        files.extend(glob.glob(pat, recursive=True))
    return sorted(set(files))


def _analyze_safetensors(base_path: str, finetuned_path: str) -> list[WeightDelta]:
    from safetensors import safe_open

    base_files = _find_safetensor_files(base_path)
    ft_files = _find_safetensor_files(finetuned_path)
    if not base_files or not ft_files:
        return []

    base_keys: dict[str, str] = {}
    for f in base_files:
        with safe_open(f, framework="pt") as sf:
            for key in sf.keys():
                base_keys[key] = f

    ft_keys: dict[str, str] = {}
    for f in ft_files:
        with safe_open(f, framework="pt") as sf:
            for key in sf.keys():
                ft_keys[key] = f

    common_keys = sorted(set(base_keys.keys()) & set(ft_keys.keys()))
    deltas = []
    for key in common_keys:
        with safe_open(base_keys[key], framework="pt") as sf:
            b_w = sf.get_tensor(key).float()
        with safe_open(ft_keys[key], framework="pt") as sf:
            f_w = sf.get_tensor(key).float()

        if b_w.shape != f_w.shape:
            continue

        delta = f_w - b_w
        l2_norm = torch.norm(delta).item()
        cos_sim = F.cosine_similarity(b_w.flatten(), f_w.flatten(), dim=0).item()

        mean_b = b_w.abs().mean().item()
        pct_1 = (delta.abs() > 0.01 * mean_b).float().mean().item() if mean_b > 0 else 0.0
        pct_10 = (delta.abs() > 0.1 * mean_b).float().mean().item() if mean_b > 0 else 0.0

        deltas.append(WeightDelta(
            layer_name=key,
            layer_type=_classify_layer_type(key),
            l2_norm_delta=l2_norm,
            cosine_similarity=cos_sim,
            pct_weights_changed_1pct=pct_1,
            pct_weights_changed_10pct=pct_10,
            magnitude_rank=0,
        ))

        del b_w, f_w, delta

    deltas.sort(key=lambda x: x.l2_norm_delta, reverse=True)
    for i, d in enumerate(deltas):
        d.magnitude_rank = i + 1
    return deltas


def _analyze_mock() -> list[WeightDelta]:
    from tests.fixtures.mock_model import MockModel
    base_model = MockModel()
    finetuned_model = MockModel()
    with torch.no_grad():
        for p in finetuned_model.parameters():
            p.add_(torch.randn_like(p) * 0.05)

    base_sd = base_model.state_dict()
    fine_sd = finetuned_model.state_dict()
    deltas = []
    for name in base_sd:
        b_w = base_sd[name].float()
        f_w = fine_sd[name].float()
        delta = f_w - b_w
        l2_norm = torch.norm(delta).item()
        cos_sim = F.cosine_similarity(b_w.flatten(), f_w.flatten(), dim=0).item()
        mean_b = b_w.abs().mean().item()
        pct_1 = (delta.abs() > 0.01 * mean_b).float().mean().item() if mean_b > 0 else 0.0
        pct_10 = (delta.abs() > 0.1 * mean_b).float().mean().item() if mean_b > 0 else 0.0
        deltas.append(WeightDelta(
            layer_name=name, layer_type=_classify_layer_type(name),
            l2_norm_delta=l2_norm, cosine_similarity=cos_sim,
            pct_weights_changed_1pct=pct_1, pct_weights_changed_10pct=pct_10,
            magnitude_rank=0,
        ))
    deltas.sort(key=lambda x: x.l2_norm_delta, reverse=True)
    for i, d in enumerate(deltas):
        d.magnitude_rank = i + 1
    return deltas


def analyze_weights(base_model_path: str, finetuned_model_path: str) -> list[WeightDelta]:
    if base_model_path == "mock" or finetuned_model_path == "mock":
        return _analyze_mock()

    base_resolved = _resolve_model_path(base_model_path)
    ft_resolved = _resolve_model_path(finetuned_model_path)

    if base_resolved is None:
        logger.warning("weight_analysis_skipped", reason=f"Cannot resolve path for base model: {base_model_path}")
        return []
    if ft_resolved is None:
        logger.warning("weight_analysis_skipped", reason=f"Cannot resolve path for finetuned model: {finetuned_model_path}")
        return []

    return _analyze_safetensors(base_resolved, ft_resolved)
