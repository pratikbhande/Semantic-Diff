from datetime import datetime
from collections import defaultdict
from semantic_diff.types import ProbeResult, DimensionScore, CapabilityReport, StyleMetrics
from semantic_diff.core.statistical import compute_confidence_interval, assess_significance

def build_capability_report(
    report_id: str,
    base_model_id: str,
    finetuned_model_id: str,
    base_results: list[ProbeResult],
    finetuned_results: list[ProbeResult],
    weight_deltas: list = None,
    style_metrics: StyleMetrics = None,
    total_runtime_seconds: float = 0.0,
    cache_hits: int = 0
) -> CapabilityReport:
    
    base_by_dim = defaultdict(list)
    for r in base_results:
        base_by_dim[r.dimension].append(r)
        
    tuned_by_dim = defaultdict(list)
    for r in finetuned_results:
        tuned_by_dim[r.dimension].append(r)
        
    dimension_scores = []
    all_dims = set(base_by_dim.keys()) | set(tuned_by_dim.keys())
    
    for dim in all_dims:
        b_res = base_by_dim.get(dim, [])
        t_res = tuned_by_dim.get(dim, [])
        
        b_scores = [r.score for r in b_res]
        t_scores = [r.score for r in t_res]
        
        b_mean = sum(b_scores) / len(b_scores) if b_scores else 0.0
        t_mean = sum(t_scores) / len(t_scores) if t_scores else 0.0
        
        delta = t_mean - b_mean
        delta_pct = (delta / b_mean * 100.0) if b_mean > 0 else 0.0
        
        direction = "gained" if delta > 0 else "lost" if delta < 0 else "neutral"
        
        ci = compute_confidence_interval(b_scores, t_scores)
        significance = assess_significance(delta, ci)
        
        ds = DimensionScore(
            dimension=dim,
            base_score=b_mean,
            finetuned_score=t_mean,
            delta=delta,
            delta_pct=delta_pct,
            direction=direction,
            significance=significance,
            confidence_interval=ci,
            probe_count=max(len(b_res), len(t_res)),
            base_responses=b_res,
            finetuned_responses=t_res
        )
        dimension_scores.append(ds)
        
    overall_delta = sum(ds.delta for ds in dimension_scores) / len(dimension_scores) if dimension_scores else 0.0
    
    sorted_dims = sorted(dimension_scores, key=lambda x: x.delta, reverse=True)
    top_gains = [(d.dimension, d.delta) for d in sorted_dims if d.delta > 0][:3]
    top_losses = [(d.dimension, d.delta) for d in reversed(sorted_dims) if d.delta < 0][:3]
    
    net_assessment = "neutral"
    if overall_delta > 0.05:
        net_assessment = "improved"
    elif overall_delta < -0.05:
        net_assessment = "degraded"
    elif any(d.significance == "major" for d in dimension_scores):
        net_assessment = "mixed"
        
    most_changed_layers = []
    layers_changed_count = 0
    if weight_deltas:
        most_changed_layers = [w.layer_name for w in sorted(weight_deltas, key=lambda x: x.l2_norm_delta, reverse=True)[:5]]
        layers_changed_count = sum(1 for w in weight_deltas if w.l2_norm_delta > 0.01)
        
    if not style_metrics:
        style_metrics = StyleMetrics(0.0, 0.0, 0.0, 0.0, 0.0)
        
    return CapabilityReport(
        report_id=report_id,
        generated_at=datetime.now(),
        base_model_id=base_model_id,
        finetuned_model_id=finetuned_model_id,
        dimension_scores=dimension_scores,
        overall_score_delta=overall_delta,
        top_gains=top_gains,
        top_losses=top_losses,
        net_assessment=net_assessment,
        weight_deltas=weight_deltas or [],
        most_changed_layers=most_changed_layers,
        layers_changed_count=layers_changed_count,
        style_metrics=style_metrics,
        total_probes_run=len(base_results) + len(finetuned_results),
        total_runtime_seconds=total_runtime_seconds,
        cache_hits=cache_hits
    )
