import json
import time
import gc
from typing import List, Union
from datetime import datetime

from semantic_diff.types import (
    CapabilityReport, ProbeResult, DimensionScore, StyleMetrics, WeightDelta,
    UnifiedReport,
)
from semantic_diff.core.model_loader import ModelLoader
from semantic_diff.core.probe_bank import PROBES
from semantic_diff.core.probe_runner import ProbeRunner
from semantic_diff.core.capability_scorer import build_capability_report
from semantic_diff.core.weight_analyzer import analyze_weights
from semantic_diff.analyzers.style_analyzer import analyze_style
from semantic_diff.plugins.registry import registry
from semantic_diff.core.engine import AnalysisEngine
from semantic_diff.config import Settings

def compare(
    base: str,
    finetuned: str,
    dimensions: Union[str, List[str]] = "all",
    quick: bool = False,
    device: str = "cpu",
    use_cache: bool = True,
    use_weights: bool = True
) -> CapabilityReport:
    start_time = time.time()
    loader = ModelLoader()
    runner = ProbeRunner()
    
    # Load plugins
    registry.discover()
    all_probes = list(PROBES)
    for p in registry.list().values():
        all_probes.extend(p.get_probes())
    
    probes_to_run = all_probes
    if dimensions != "all":
        dims = [dimensions] if isinstance(dimensions, str) else dimensions
        probes_to_run = [p for p in all_probes if p.dimension in dims]
        
    if quick:
        filtered = []
        counts = {}
        for p in probes_to_run:
            counts[p.dimension] = counts.get(p.dimension, 0) + 1
            if counts[p.dimension] <= 5:
                filtered.append(p)
        probes_to_run = filtered
        
    base_model = loader.load(base, device=device)
    base_results = runner.run_probes(base_model, probes_to_run, use_cache=use_cache)
    del base_model
    gc.collect()
    
    finetuned_model = loader.load(finetuned, device=device)
    finetuned_results = runner.run_probes(finetuned_model, probes_to_run, use_cache=use_cache)
    del finetuned_model
    gc.collect()
    
    weight_deltas = []
    if use_weights:
        weight_deltas = analyze_weights(base, finetuned)
        
    b_responses = [r.response for r in base_results]
    f_responses = [r.response for r in finetuned_results]
    style_metrics = analyze_style(b_responses, f_responses)
    
    total_runtime = time.time() - start_time
    report = build_capability_report(
        report_id=f"rep_{int(time.time())}",
        base_model_id=base,
        finetuned_model_id=finetuned,
        base_results=base_results,
        finetuned_results=finetuned_results,
        weight_deltas=weight_deltas,
        style_metrics=style_metrics,
        total_runtime_seconds=total_runtime,
        cache_hits=runner.cache.hits
    )
    return report

def score(model: str, dimensions: Union[str, List[str]] = "all", device: str = "cpu") -> List[ProbeResult]:
    loader = ModelLoader()
    runner = ProbeRunner()
    
    registry.discover()
    all_probes = list(PROBES)
    for p in registry.list().values():
        all_probes.extend(p.get_probes())
        
    probes_to_run = all_probes
    if dimensions != "all":
        dims = [dimensions] if isinstance(dimensions, str) else dimensions
        probes_to_run = [p for p in all_probes if p.dimension in dims]
        
    loaded = loader.load(model, device=device)
    results = runner.run_probes(loaded, probes_to_run)
    return results

def compare_v2(
    base: str,
    finetuned: str,
    tier: str = "standard",
    dimensions: Union[str, List[str]] = "all",
    device: str = "cpu",
    adapter_path: str | None = None,
    skip_analyzers: list[str] | None = None,
) -> UnifiedReport:
    settings = Settings(device=device, default_tier=tier)
    engine = AnalysisEngine(settings=settings)
    return engine.run(
        base=base, finetuned=finetuned, tier=tier,
        dimensions=dimensions, adapter_path=adapter_path,
        skip_analyzers=skip_analyzers,
    )


def analyze_models(
    base_model: str,
    finetuned_model: str,
    dimensions: Union[str, List[str]] = "all",
    tier: str = "quick",
    device: str = "cpu",
    adapter_path: str | None = None,
) -> UnifiedReport:
    return compare_v2(
        base=base_model,
        finetuned=finetuned_model,
        tier=tier,
        dimensions=dimensions,
        device=device,
        adapter_path=adapter_path,
    )


def load_report(path: str) -> CapabilityReport:
    with open(path) as f:
        data = json.load(f)
        
    # Reconstruct datetime
    if "generated_at" in data:
        data["generated_at"] = datetime.fromisoformat(data["generated_at"])
        
    # Reconstruct lists of objects
    data["dimension_scores"] = [DimensionScore(**d) for d in data.get("dimension_scores", [])]
    for ds in data["dimension_scores"]:
        ds.base_responses = [ProbeResult(**r) for r in ds.base_responses]
        ds.finetuned_responses = [ProbeResult(**r) for r in ds.finetuned_responses]
        
    data["weight_deltas"] = [WeightDelta(**w) for w in data.get("weight_deltas", [])]
    data["style_metrics"] = StyleMetrics(**data.get("style_metrics", {}))
    
    # Ignore methods, pass kwargs to CapabilityReport
    return CapabilityReport(**data)
