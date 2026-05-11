import os
import json
import time
import math
import torch
import structlog

from semantic_diff.types import AnalyzerResult, LoRADecompositionResult

logger = structlog.get_logger()


def compute_effective_rank(M: torch.Tensor) -> float:
    s = torch.linalg.svdvals(M.float())
    s = s[s > 1e-10]
    if len(s) == 0:
        return 0.0
    p = s / s.sum()
    entropy = -(p * p.log()).sum().item()
    return math.exp(entropy)


class LoRADecomposer:
    def analyze(
        self,
        adapter_path: str | None,
        configured_rank: int = 16,
    ) -> AnalyzerResult:
        start = time.time()

        if adapter_path is None or not os.path.isdir(adapter_path):
            return AnalyzerResult(
                analyzer_name="lora_decomposer", status="skipped",
                runtime_seconds=time.time() - start,
                data={"reason": "No adapter path provided or path does not exist"},
            )

        config_path = os.path.join(adapter_path, "adapter_config.json")
        if os.path.exists(config_path):
            with open(config_path) as f:
                cfg = json.load(f)
            configured_rank = cfg.get("r", configured_rank)

        try:
            from safetensors import safe_open
        except ImportError:
            return AnalyzerResult(
                analyzer_name="lora_decomposer", status="skipped",
                runtime_seconds=time.time() - start,
                data={"reason": "safetensors not installed"},
            )

        safetensor_files = [
            os.path.join(adapter_path, f)
            for f in os.listdir(adapter_path) if f.endswith(".safetensors")
        ]
        if not safetensor_files:
            return AnalyzerResult(
                analyzer_name="lora_decomposer", status="skipped",
                runtime_seconds=time.time() - start,
                data={"reason": "No safetensors files found in adapter path"},
            )

        lora_a: dict[str, torch.Tensor] = {}
        lora_b: dict[str, torch.Tensor] = {}

        for sf_path in safetensor_files:
            with safe_open(sf_path, framework="pt") as sf:
                for key in sf.keys():
                    tensor = sf.get_tensor(key)
                    if "lora_A" in key:
                        base_name = key.replace(".lora_A.weight", "").replace(".lora_A.default.weight", "")
                        lora_a[base_name] = tensor
                    elif "lora_B" in key:
                        base_name = key.replace(".lora_B.weight", "").replace(".lora_B.default.weight", "")
                        lora_b[base_name] = tensor

        common_layers = sorted(set(lora_a.keys()) & set(lora_b.keys()))

        effective_ranks: dict[str, float] = {}
        utilization: dict[str, float] = {}
        impact: dict[str, float] = {}
        total_impact = 0.0

        for layer in common_layers:
            A = lora_a[layer].float()
            B = lora_b[layer].float()
            merged = B @ A
            eff_rank = compute_effective_rank(merged)
            effective_ranks[layer] = eff_rank
            utilization[layer] = eff_rank / configured_rank if configured_rank > 0 else 0.0
            layer_impact = torch.norm(merged).item()
            impact[layer] = layer_impact
            total_impact += layer_impact

        if total_impact > 0:
            impact = {k: v / total_impact for k, v in impact.items()}

        wasted = 0.0
        if effective_ranks:
            mean_util = sum(utilization.values()) / len(utilization)
            wasted = (1.0 - mean_util) * 100.0

        result = LoRADecompositionResult(
            effective_rank_by_layer=effective_ranks,
            rank_utilization_by_layer=utilization,
            configured_rank=configured_rank,
            adapter_impact_by_layer=impact,
            wasted_capacity_pct=wasted,
        )

        return AnalyzerResult(
            analyzer_name="lora_decomposer", status="completed",
            runtime_seconds=time.time() - start, data=result.__dict__,
        )
