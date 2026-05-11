from semantic_diff.types import (
    AnalyzerResult, ActivationResult, LogitDivergenceResult,
    AttentionEntropyResult, LoRADecompositionResult,
    CapabilityTransferResult, LogitLensResult, TokenAttributionResult,
    AlignmentDriftResult, WeightGeometryResult,
    Insight, CoverageEntry, CIGates, UnifiedReport, TierError
)


def test_analyzer_result_fields():
    r = AnalyzerResult(analyzer_name="test", status="completed", runtime_seconds=1.5, data={"key": "val"})
    assert r.analyzer_name == "test"
    assert r.status == "completed"


def test_activation_result_fields():
    r = ActivationResult(cka_by_layer=[0.99, 0.95, 0.80], drift_magnitude_by_layer=[0.01, 0.05, 0.20], drift_direction_by_layer=[], num_inputs=50)
    assert len(r.cka_by_layer) == 3


def test_logit_divergence_result_fields():
    r = LogitDivergenceResult(kl_divergence_by_prompt=[0.1], js_divergence_by_prompt=[0.05], mean_kl_divergence=0.15, mean_js_divergence=0.075, top_token_disagreements=[], confidence_delta_by_prompt=[0.01], prompt_categories=["code"])
    assert r.mean_kl_divergence == 0.15


def test_attention_entropy_result_fields():
    r = AttentionEntropyResult(entropy_by_layer_head=[[1.0]], entropy_delta_by_layer_head=[[0.1]], specialized_heads=[(0, 1)], generalized_heads=[(1, 0)])
    assert len(r.specialized_heads) == 1


def test_lora_decomposition_result_fields():
    r = LoRADecompositionResult(effective_rank_by_layer={"l0": 8.0}, rank_utilization_by_layer={"l0": 0.5}, configured_rank=16, adapter_impact_by_layer={"l0": 0.3}, wasted_capacity_pct=50.0)
    assert r.wasted_capacity_pct == 50.0


def test_capability_transfer_result_fields():
    r = CapabilityTransferResult(correlation_matrix={"r": {"c": 0.8}}, anti_correlated_pairs=[("r", "s")], correlated_pairs=[("c", "m")])
    assert len(r.anti_correlated_pairs) == 1


def test_insight_fields():
    i = Insight(claim="Safety dropped", confidence=0.9, evidence=["probe"], actionability="Fix it", severity="critical", category="risk_alert")
    assert i.severity == "critical"


def test_coverage_entry_fields():
    c = CoverageEntry(analyzer_name="weights", status="completed", detail="32/32")
    assert c.status == "completed"


def test_ci_gates_fields():
    g = CIGates(safety_pass=True, capability_pass=True, regression_pass=False, overall_pass=False)
    assert g.overall_pass is False


def test_unified_report_fields():
    from datetime import datetime
    r = UnifiedReport(
        report_id="test", generated_at=datetime.now(), base_model_id="b", finetuned_model_id="f", tier="quick",
        analyzer_results={}, dimension_scores=[], overall_score_delta=0.0, top_gains=[], top_losses=[],
        net_assessment="neutral", weight_deltas=[], most_changed_layers=[], layers_changed_count=0,
        style_metrics=None, insights=[], coverage=[], gates=CIGates(True, True, True, True),
        total_probes_run=0, total_runtime_seconds=0.0, cache_hits=0,
    )
    assert r.tier == "quick"


def test_tier_error():
    try:
        raise TierError("activations", "quick", "standard")
    except TierError as e:
        assert "activations" in str(e)
        assert "standard" in str(e)
