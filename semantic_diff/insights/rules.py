from semantic_diff.types import AnalyzerResult, Insight, DimensionScore
from semantic_diff.insights.confidence import compute_confidence, severity_from_magnitude


def rule_capability_regression(
    dimension_scores: list[DimensionScore],
    analyzer_results: dict[str, AnalyzerResult],
) -> list[Insight]:
    insights = []
    for ds in dimension_scores:
        if ds.delta < -0.05 and ds.significance in ("major", "significant"):
            supporting = [
                v for v in analyzer_results.values() if v.status == "completed"
            ]
            confidence = compute_confidence(
                f"{ds.dimension} regression",
                supporting,
                agreement_count=1,
                total_sources=max(len(supporting), 1),
            )
            insights.append(Insight(
                claim=f"{ds.dimension} capability regressed by {abs(ds.delta)*100:.1f}%",
                confidence=confidence,
                evidence=[
                    f"Base score: {ds.base_score:.3f}, Finetuned: {ds.finetuned_score:.3f}",
                    f"Significance: {ds.significance}",
                ],
                actionability=f"Review training data for {ds.dimension} coverage. Consider adding {ds.dimension}-focused examples.",
                severity=severity_from_magnitude(ds.delta),
                category="capability_regression",
            ))
    return insights


def rule_capability_gain(
    dimension_scores: list[DimensionScore],
    analyzer_results: dict[str, AnalyzerResult],
) -> list[Insight]:
    insights = []
    for ds in dimension_scores:
        if ds.delta > 0.05 and ds.significance in ("major", "significant"):
            supporting = [
                v for v in analyzer_results.values() if v.status == "completed"
            ]
            confidence = compute_confidence(
                f"{ds.dimension} gain",
                supporting,
                agreement_count=1,
                total_sources=max(len(supporting), 1),
            )
            insights.append(Insight(
                claim=f"{ds.dimension} capability improved by {ds.delta*100:.1f}%",
                confidence=confidence,
                evidence=[
                    f"Base score: {ds.base_score:.3f}, Finetuned: {ds.finetuned_score:.3f}",
                    f"Significance: {ds.significance}",
                ],
                actionability="Training data was effective for this dimension.",
                severity="informational",
                category="capability_gain",
            ))
    return insights


def rule_weight_concentration(
    analyzer_results: dict[str, AnalyzerResult],
) -> list[Insight]:
    wd = analyzer_results.get("weight_diff")
    if not wd or wd.status != "completed":
        return []

    deltas = wd.data.get("weight_deltas", [])
    if not deltas:
        return []

    total_norm = sum(d.get("l2_norm_delta", 0) for d in deltas)
    if total_norm == 0:
        return []

    sorted_deltas = sorted(deltas, key=lambda d: d.get("l2_norm_delta", 0), reverse=True)
    top_3_norm = sum(d.get("l2_norm_delta", 0) for d in sorted_deltas[:3])
    concentration = top_3_norm / total_norm

    if concentration > 0.5:
        top_names = [d.get("layer_name", "?") for d in sorted_deltas[:3]]
        return [Insight(
            claim=f"Weight changes are concentrated: top 3 layers account for {concentration*100:.0f}% of total change",
            confidence=0.9,
            evidence=[f"Top layers: {', '.join(top_names)}"],
            actionability="Concentrated changes may indicate the model learned a narrow adaptation. Check if other capabilities are preserved.",
            severity="notable",
            category="weight_analysis",
        )]
    return []


def rule_lora_waste(
    analyzer_results: dict[str, AnalyzerResult],
) -> list[Insight]:
    lora = analyzer_results.get("lora_decomposer")
    if not lora or lora.status != "completed":
        return []

    wasted = lora.data.get("wasted_capacity_pct", 0)
    if wasted > 50:
        return [Insight(
            claim=f"LoRA adapter wastes {wasted:.0f}% of its rank capacity",
            confidence=0.85,
            evidence=[
                f"Configured rank: {lora.data.get('configured_rank', '?')}",
                f"Mean utilization: {100 - wasted:.0f}%",
            ],
            actionability=f"Consider reducing LoRA rank to {max(1, int(lora.data.get('configured_rank', 16) * (100 - wasted) / 100))} to save memory without losing quality.",
            severity="notable",
            category="efficiency",
        )]
    return []


def rule_attention_specialization(
    analyzer_results: dict[str, AnalyzerResult],
) -> list[Insight]:
    attn = analyzer_results.get("attention_entropy")
    if not attn or attn.status != "completed":
        return []

    specialized = attn.data.get("specialized_heads", [])
    generalized = attn.data.get("generalized_heads", [])

    insights = []
    if len(specialized) > 5:
        insights.append(Insight(
            claim=f"{len(specialized)} attention heads became more specialized (lower entropy)",
            confidence=0.75,
            evidence=[f"Specialized heads: {specialized[:5]}..."],
            actionability="The model developed focused attention patterns, likely learning task-specific features.",
            severity="informational",
            category="attention_pattern",
        ))
    if len(generalized) > 5:
        insights.append(Insight(
            claim=f"{len(generalized)} attention heads became more generalized (higher entropy)",
            confidence=0.75,
            evidence=[f"Generalized heads: {generalized[:5]}..."],
            actionability="Some heads lost focus, which may indicate catastrophic forgetting in specific areas.",
            severity="notable",
            category="attention_pattern",
        ))
    return insights


def rule_capability_tradeoff(
    analyzer_results: dict[str, AnalyzerResult],
) -> list[Insight]:
    ct = analyzer_results.get("capability_transfer")
    if not ct or ct.status != "completed":
        return []

    anti = ct.data.get("anti_correlated_pairs", [])
    if not anti:
        return []

    pair_strs = [f"{a}-{b}" for a, b in anti[:3]]
    return [Insight(
        claim=f"Capability tradeoffs detected: {', '.join(pair_strs)}",
        confidence=0.7,
        evidence=[f"Anti-correlated pairs: {anti}"],
        actionability="Improvements in one area came at the cost of another. Consider multi-task training or capability-specific LoRA modules.",
        severity="critical",
        category="capability_tradeoff",
    )]


ALL_RULES = [
    rule_capability_regression,
    rule_capability_gain,
    rule_weight_concentration,
    rule_lora_waste,
    rule_attention_specialization,
    rule_capability_tradeoff,
]
