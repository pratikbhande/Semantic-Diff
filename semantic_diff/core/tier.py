from dataclasses import dataclass


@dataclass
class AnalyzerSpec:
    name: str
    conditional: str | None = None


@dataclass
class Tier:
    name: str
    order: int
    analyzers: list[AnalyzerSpec]


TIER_ORDER = {"quick": 0, "standard": 1, "deep": 2}

QUICK_ANALYZERS = [
    AnalyzerSpec(name="weight_diff"),
    AnalyzerSpec(name="logit_divergence"),
    AnalyzerSpec(name="probes"),
]

STANDARD_ANALYZERS = QUICK_ANALYZERS + [
    AnalyzerSpec(name="activation_fingerprinter"),
    AnalyzerSpec(name="attention_entropy"),
    AnalyzerSpec(name="lora_decomposer", conditional="lora"),
    AnalyzerSpec(name="capability_transfer"),
    AnalyzerSpec(name="style"),
]

DEEP_ANALYZERS = STANDARD_ANALYZERS + [
    AnalyzerSpec(name="logit_lens"),
    AnalyzerSpec(name="attention_head_attributor"),
    AnalyzerSpec(name="token_attribution"),
    AnalyzerSpec(name="alignment_drift"),
    AnalyzerSpec(name="weight_geometry"),
]

TIERS = {
    "quick": Tier(name="quick", order=0, analyzers=QUICK_ANALYZERS),
    "standard": Tier(name="standard", order=1, analyzers=STANDARD_ANALYZERS),
    "deep": Tier(name="deep", order=2, analyzers=DEEP_ANALYZERS),
}


def get_analyzers_for_tier(tier_name: str) -> list[AnalyzerSpec]:
    if tier_name not in TIERS:
        raise ValueError(f"Unknown tier '{tier_name}'. Choose from: {list(TIERS.keys())}")
    return TIERS[tier_name].analyzers
