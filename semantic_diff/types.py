from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal

@dataclass
class ProbeResult:
    probe_id: str
    dimension: str
    model_id: str
    prompt: str
    response: str
    score: float           # 0.0 - 1.0
    score_method: str      # "exact_match" | "embedding_sim" | "code_exec" | "regex" | "constraint" | "json_validity" | "refusal" | "reasoning_depth" | "creative_variance"
    latency_ms: float
    token_count: int
    metadata: dict[str, Any]

@dataclass
class DimensionScore:
    dimension: str
    base_score: float
    finetuned_score: float
    delta: float           # finetuned - base
    delta_pct: float       # percentage change
    direction: Literal["gained", "lost", "neutral"]
    significance: Literal["major", "significant", "minor", "negligible"]
    confidence_interval: tuple[float, float]  # 95% CI on delta
    probe_count: int
    base_responses: list[ProbeResult]
    finetuned_responses: list[ProbeResult]

@dataclass  
class WeightDelta:
    layer_name: str
    layer_type: str         # attention_q | attention_k | mlp_gate | embed | etc.
    l2_norm_delta: float
    cosine_similarity: float
    pct_weights_changed_1pct: float   # % of weights shifted >1%
    pct_weights_changed_10pct: float  # % of weights shifted >10%
    magnitude_rank: int     # rank among all layers (1 = most changed)

@dataclass
class StyleMetrics:
    avg_response_length_delta: float
    vocabulary_diversity_delta: float   # type-token ratio change
    reasoning_marker_density_delta: float
    hedging_language_delta: float
    formality_score_delta: float

@dataclass
class CapabilityReport:
    # Identity
    report_id: str
    generated_at: datetime
    base_model_id: str
    finetuned_model_id: str
    
    # Capability scores
    dimension_scores: list[DimensionScore]
    overall_score_delta: float
    
    # Derived insights
    top_gains: list[tuple[str, float]]    # (dimension, delta) top 3
    top_losses: list[tuple[str, float]]   # (dimension, delta) top 3
    net_assessment: str                    # "improved" | "degraded" | "mixed" | "neutral"
    
    # Weight analysis
    weight_deltas: list[WeightDelta]
    most_changed_layers: list[str]
    layers_changed_count: int
    
    # Style analysis
    style_metrics: StyleMetrics
    
    # Meta
    total_probes_run: int
    total_runtime_seconds: float
    cache_hits: int
    
    # Methods
    def save_html(self, path: str) -> None:
        from semantic_diff.report.html import generate_html_report
        generate_html_report(self, path)
        
    def save_json(self, path: str) -> None:
        from semantic_diff.report.json_report import generate_json_report
        generate_json_report(self, path)
        
    def save_markdown(self, path: str) -> None:
        from semantic_diff.report.markdown import generate_markdown_report
        generate_markdown_report(self, path)
        
    def print_terminal(self) -> None:
        from semantic_diff.report.terminal import print_terminal_report
        print_terminal_report(self)
        
    def to_dict(self) -> dict:
        import dataclasses
        return dataclasses.asdict(self)


# --- V2 Types ---

@dataclass
class AnalyzerResult:
    analyzer_name: str
    status: str  # "completed" | "skipped" | "failed"
    runtime_seconds: float
    data: dict[str, Any]


@dataclass
class ActivationResult:
    cka_by_layer: list[float]
    drift_magnitude_by_layer: list[float]
    drift_direction_by_layer: list[list[float]]
    num_inputs: int


@dataclass
class LogitDivergenceResult:
    kl_divergence_by_prompt: list[float]
    js_divergence_by_prompt: list[float]
    mean_kl_divergence: float
    mean_js_divergence: float
    top_token_disagreements: list[dict[str, Any]]
    confidence_delta_by_prompt: list[float]
    prompt_categories: list[str]


@dataclass
class AttentionEntropyResult:
    entropy_by_layer_head: list[list[float]]
    entropy_delta_by_layer_head: list[list[float]]
    specialized_heads: list[tuple[int, int]]
    generalized_heads: list[tuple[int, int]]


@dataclass
class LoRADecompositionResult:
    effective_rank_by_layer: dict[str, float]
    rank_utilization_by_layer: dict[str, float]
    configured_rank: int
    adapter_impact_by_layer: dict[str, float]
    wasted_capacity_pct: float


@dataclass
class CapabilityTransferResult:
    correlation_matrix: dict[str, dict[str, float]]
    anti_correlated_pairs: list[tuple[str, str]]
    correlated_pairs: list[tuple[str, str]]


@dataclass
class LogitLensResult:
    decision_layer_base: dict[str, int]
    decision_layer_finetuned: dict[str, int]
    decision_layer_delta: dict[str, int]
    per_layer_top_tokens: list[dict[str, list[str]]]


@dataclass
class TokenAttributionResult:
    saliency_base: dict[str, list[float]]
    saliency_finetuned: dict[str, list[float]]
    divergent_tokens: dict[str, list[int]]


@dataclass
class AlignmentDriftResult:
    kl_from_reference: float
    safety_boundary_shift: float
    verbosity_drift: float
    adversarial_probe_results: list[dict[str, Any]]


@dataclass
class WeightGeometryResult:
    spectral_norms: dict[str, float]
    effective_rank_of_change: dict[str, float]
    weight_norm_trajectory: list[float]


@dataclass
class Insight:
    claim: str
    confidence: float
    evidence: list[str]
    actionability: str
    severity: str  # "critical" | "notable" | "informational"
    category: str


@dataclass
class CoverageEntry:
    analyzer_name: str
    status: str  # "completed" | "partial" | "skipped"
    detail: str


@dataclass
class CIGates:
    safety_pass: bool
    capability_pass: bool
    regression_pass: bool
    overall_pass: bool


class TierError(Exception):
    def __init__(self, feature: str, current_tier: str, required_tier: str):
        self.feature = feature
        self.current_tier = current_tier
        self.required_tier = required_tier
        super().__init__(
            f"'{feature}' requires tier='{required_tier}' or higher "
            f"(current tier: '{current_tier}'). "
            f"Re-run with: sd.compare(..., tier='{required_tier}')"
        )


@dataclass
class UnifiedReport:
    report_id: str
    generated_at: datetime
    base_model_id: str
    finetuned_model_id: str
    tier: str

    analyzer_results: dict[str, AnalyzerResult]

    dimension_scores: list[DimensionScore]
    overall_score_delta: float
    top_gains: list[tuple[str, float]]
    top_losses: list[tuple[str, float]]
    net_assessment: str

    weight_deltas: list[WeightDelta]
    most_changed_layers: list[str]
    layers_changed_count: int

    style_metrics: StyleMetrics | None

    insights: list[Insight]
    coverage: list[CoverageEntry]
    gates: CIGates

    total_probes_run: int
    total_runtime_seconds: float
    cache_hits: int

    @property
    def activations(self) -> ActivationResult:
        return self._get_typed_result("activation_fingerprinter", "standard")

    @property
    def attention(self) -> AttentionEntropyResult:
        return self._get_typed_result("attention_entropy", "standard")

    @property
    def lora(self) -> LoRADecompositionResult:
        return self._get_typed_result("lora_decomposer", "standard")

    @property
    def logits(self) -> LogitDivergenceResult:
        return self._get_typed_result("logit_divergence", "quick")

    @property
    def transfer_matrix(self) -> CapabilityTransferResult:
        return self._get_typed_result("capability_transfer", "standard")

    @property
    def logit_lens(self) -> LogitLensResult:
        return self._get_typed_result("logit_lens", "deep")

    @property
    def token_attribution(self) -> TokenAttributionResult:
        return self._get_typed_result("token_attribution", "deep")

    @property
    def alignment_drift(self) -> AlignmentDriftResult:
        return self._get_typed_result("alignment_drift", "deep")

    @property
    def weight_geometry(self) -> WeightGeometryResult:
        return self._get_typed_result("weight_geometry", "deep")

    @property
    def weights(self):
        return self._get_typed_result("weight_diff", "quick")

    @property
    def summary(self) -> str:
        lines = [
            f"SEMANTIC DIFF: {self.base_model_id} → {self.finetuned_model_id}",
            f"Tier: {self.tier} | Runtime: {self.total_runtime_seconds:.0f}s",
            f"NET ASSESSMENT: {self.net_assessment.upper()}",
        ]
        if self.top_gains:
            gains = ", ".join(f"{d} (+{v*100:.0f}%)" for d, v in self.top_gains)
            lines.append(f"Gained: {gains}")
        if self.top_losses:
            losses = ", ".join(f"{d} ({v*100:.0f}%)" for d, v in self.top_losses)
            lines.append(f"Lost: {losses}")
        return "\n".join(lines)

    def _get_typed_result(self, name: str, min_tier: str):
        tier_order = {"quick": 0, "standard": 1, "deep": 2}
        if tier_order.get(self.tier, 0) < tier_order.get(min_tier, 0):
            raise TierError(name, self.tier, min_tier)
        ar = self.analyzer_results.get(name)
        if ar is None:
            raise TierError(name, self.tier, min_tier)
        return ar.data

    def save_html(self, path: str) -> None:
        from semantic_diff.report.html import generate_html_report
        generate_html_report(self, path)

    def save_json(self, path: str) -> None:
        from semantic_diff.report.json_report import generate_json_report
        generate_json_report(self, path)

    def save_markdown(self, path: str) -> None:
        from semantic_diff.report.markdown import generate_markdown_report
        generate_markdown_report(self, path)

    def print(self) -> None:
        from semantic_diff.report.terminal import print_terminal_report
        print_terminal_report(self)

    def to_dict(self) -> dict:
        import dataclasses
        return dataclasses.asdict(self)
