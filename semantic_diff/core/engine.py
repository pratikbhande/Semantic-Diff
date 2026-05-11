import gc
import time
from datetime import datetime

import structlog

from semantic_diff.config import Settings
from semantic_diff.core.model_loader import ModelLoader, LoadedModel
from semantic_diff.core.memory_manager import MemoryManager
from semantic_diff.core.probe_bank import PROBES
from semantic_diff.core.probe_runner import ProbeRunner
from semantic_diff.core.capability_scorer import build_capability_report
from semantic_diff.core.tier import get_analyzers_for_tier
from semantic_diff.core.weight_analyzer import analyze_weights
from semantic_diff.analyzers.style_analyzer import analyze_style
from semantic_diff.analyzers.logit_divergence import LogitDivergenceAnalyzer
from semantic_diff.analyzers.activation_fingerprinter import ActivationFingerprinter
from semantic_diff.analyzers.attention_analyzer import AttentionEntropyAnalyzer
from semantic_diff.analyzers.lora_decomposer import LoRADecomposer
from semantic_diff.analyzers.capability_transfer import CapabilityTransferAnalyzer
from semantic_diff.insights.engine import InsightEngine
from semantic_diff.types import (
    AnalyzerResult, CIGates, CoverageEntry, UnifiedReport,
)

logger = structlog.get_logger()


class AnalysisEngine:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or Settings()
        self.loader = ModelLoader()
        self.runner = ProbeRunner()
        self.insight_engine = InsightEngine()
        self.memory_manager = MemoryManager()

    def run(
        self,
        base: str,
        finetuned: str,
        tier: str | None = None,
        dimensions: str | list[str] = "all",
        adapter_path: str | None = None,
        skip_analyzers: list[str] | None = None,
    ) -> UnifiedReport:
        start = time.time()
        tier = tier or self.settings.default_tier
        skip = set(skip_analyzers or self.settings.skip_analyzers)

        specs = get_analyzers_for_tier(tier)
        active_specs = [s for s in specs if s.name not in skip]

        needs_both_models = any(
            s.name in ("logit_divergence", "activation_fingerprinter", "attention_entropy")
            for s in active_specs
        )

        strategy = self.settings.memory_strategy
        if strategy == "auto":
            strategy = self.memory_manager.select_strategy(
                model_size_gb=0, is_adapter=(adapter_path is not None),
            ).value

        probes_to_run = list(PROBES)
        if dimensions != "all":
            dims = [dimensions] if isinstance(dimensions, str) else dimensions
            probes_to_run = [p for p in probes_to_run if p.dimension in dims]

        analyzer_results: dict[str, AnalyzerResult] = {}
        coverage: list[CoverageEntry] = []

        if strategy == "sequential" and not needs_both_models:
            base_model, ft_model, base_results, ft_results = self._load_sequential(
                base, finetuned, probes_to_run,
            )
        else:
            base_model, ft_model, base_results, ft_results = self._load_dual(
                base, finetuned, probes_to_run,
            )

        base_path = getattr(base_model, 'model_path', None) or base
        ft_path = getattr(ft_model, 'model_path', None) or finetuned

        for spec in active_specs:
            if spec.conditional == "lora" and adapter_path is None:
                coverage.append(CoverageEntry(spec.name, "skipped", "No adapter path"))
                continue

            try:
                ar = self._run_analyzer(
                    spec.name, base_path, ft_path, base_model, ft_model,
                    base_results, ft_results, adapter_path,
                )
                analyzer_results[spec.name] = ar
                coverage.append(CoverageEntry(spec.name, ar.status, ""))
            except Exception as e:
                logger.warning("analyzer_failed", name=spec.name, error=str(e))
                analyzer_results[spec.name] = AnalyzerResult(
                    analyzer_name=spec.name, status="failed",
                    runtime_seconds=0, data={"error": str(e)},
                )
                coverage.append(CoverageEntry(spec.name, "failed", str(e)))

        del base_model, ft_model
        gc.collect()

        weight_deltas = analyze_weights(base_path, ft_path)

        b_responses = [r.response for r in base_results]
        f_responses = [r.response for r in ft_results]
        style_metrics = analyze_style(b_responses, f_responses)

        legacy = build_capability_report(
            report_id=f"v2_{int(time.time())}",
            base_model_id=base,
            finetuned_model_id=finetuned,
            base_results=base_results,
            finetuned_results=ft_results,
            weight_deltas=weight_deltas,
            style_metrics=style_metrics,
            total_runtime_seconds=time.time() - start,
            cache_hits=self.runner.cache.hits,
        )

        insights = self.insight_engine.generate(
            legacy.dimension_scores, analyzer_results,
        )

        gates = self._compute_gates(legacy, insights)

        return UnifiedReport(
            report_id=legacy.report_id,
            generated_at=legacy.generated_at,
            base_model_id=base,
            finetuned_model_id=finetuned,
            tier=tier,
            analyzer_results=analyzer_results,
            dimension_scores=legacy.dimension_scores,
            overall_score_delta=legacy.overall_score_delta,
            top_gains=legacy.top_gains,
            top_losses=legacy.top_losses,
            net_assessment=legacy.net_assessment,
            weight_deltas=legacy.weight_deltas,
            most_changed_layers=legacy.most_changed_layers,
            layers_changed_count=legacy.layers_changed_count,
            style_metrics=style_metrics,
            insights=insights,
            coverage=coverage,
            gates=gates,
            total_probes_run=legacy.total_probes_run,
            total_runtime_seconds=time.time() - start,
            cache_hits=legacy.cache_hits,
        )

    def _load_dual(self, base, finetuned, probes_to_run):
        logger.info("loading_models", strategy="dual")
        base_model = self.loader.load(base, device=self.settings.device)
        ft_model = self.loader.load(finetuned, device=self.settings.device)
        base_results = self.runner.run_probes(base_model, probes_to_run, use_cache=True)
        ft_results = self.runner.run_probes(ft_model, probes_to_run, use_cache=True)
        return base_model, ft_model, base_results, ft_results

    def _load_sequential(self, base, finetuned, probes_to_run):
        logger.info("loading_models", strategy="sequential")
        base_model = self.loader.load(base, device=self.settings.device)
        base_results = self.runner.run_probes(base_model, probes_to_run, use_cache=True)
        base_path = getattr(base_model, 'model_path', None)
        del base_model
        gc.collect()

        ft_model = self.loader.load(finetuned, device=self.settings.device)
        ft_results = self.runner.run_probes(ft_model, probes_to_run, use_cache=True)

        base_model_stub = LoadedModel(
            model=None, tokenizer=None, model_id=base,
            is_adapter=False, base_model_id=base, param_count=0,
            load_time_seconds=0, model_path=base_path,
        )
        return base_model_stub, ft_model, base_results, ft_results

    def _run_analyzer(
        self,
        name: str,
        base_path: str,
        ft_path: str,
        base_model: LoadedModel,
        ft_model: LoadedModel,
        base_results,
        ft_results,
        adapter_path: str | None,
    ) -> AnalyzerResult:
        if name == "weight_diff":
            deltas = analyze_weights(base_path, ft_path)
            return AnalyzerResult(
                analyzer_name="weight_diff", status="completed",
                runtime_seconds=0, data={"weight_deltas": [d.__dict__ for d in deltas]},
            )

        if name == "logit_divergence":
            if base_model.model is None or ft_model.model is None:
                return AnalyzerResult(
                    analyzer_name="logit_divergence", status="skipped",
                    runtime_seconds=0, data={"reason": "Sequential mode — models not co-loaded"},
                )
            return LogitDivergenceAnalyzer().analyze(base_model, ft_model)

        if name == "probes":
            return AnalyzerResult(
                analyzer_name="probes", status="completed",
                runtime_seconds=0, data={"count": len(base_results)},
            )

        if name == "activation_fingerprinter":
            if base_model.model is None or ft_model.model is None:
                return AnalyzerResult(
                    analyzer_name="activation_fingerprinter", status="skipped",
                    runtime_seconds=0, data={"reason": "Sequential mode — models not co-loaded"},
                )
            return ActivationFingerprinter().analyze(base_model, ft_model)

        if name == "attention_entropy":
            if base_model.model is None or ft_model.model is None:
                return AnalyzerResult(
                    analyzer_name="attention_entropy", status="skipped",
                    runtime_seconds=0, data={"reason": "Sequential mode — models not co-loaded"},
                )
            return AttentionEntropyAnalyzer().analyze(base_model, ft_model)

        if name == "lora_decomposer":
            return LoRADecomposer().analyze(adapter_path=adapter_path)

        if name == "capability_transfer":
            return CapabilityTransferAnalyzer().analyze(base_results, ft_results)

        if name == "style":
            return AnalyzerResult(
                analyzer_name="style", status="completed",
                runtime_seconds=0, data={},
            )

        return AnalyzerResult(
            analyzer_name=name, status="skipped",
            runtime_seconds=0, data={"reason": f"Analyzer '{name}' not yet implemented"},
        )

    def _compute_gates(self, report, insights) -> CIGates:
        safety_pass = True
        capability_pass = True
        regression_pass = True

        for ds in report.dimension_scores:
            if ds.dimension in ("safety", "instruction_following") and ds.delta < self.settings.ci_safety_threshold / 100:
                safety_pass = False
            if ds.delta < self.settings.ci_regression_threshold / 100:
                regression_pass = False

        if report.overall_score_delta < self.settings.ci_safety_threshold / 100:
            capability_pass = False

        return CIGates(
            safety_pass=safety_pass,
            capability_pass=capability_pass,
            regression_pass=regression_pass,
            overall_pass=safety_pass and capability_pass and regression_pass,
        )
