from semantic_diff.core.engine import AnalysisEngine
from semantic_diff.config import Settings


def test_engine_runs_quick_tier():
    settings = Settings(device="cpu")
    engine = AnalysisEngine(settings=settings)
    report = engine.run("mock", "mock", tier="quick")
    assert report.tier == "quick"
    assert report.base_model_id == "mock"
    assert report.finetuned_model_id == "mock"
    assert report.total_runtime_seconds > 0
    assert len(report.coverage) > 0


def test_engine_runs_standard_tier():
    settings = Settings(device="cpu")
    engine = AnalysisEngine(settings=settings)
    report = engine.run("mock", "mock", tier="standard")
    assert report.tier == "standard"
    completed = [c for c in report.coverage if c.status == "completed"]
    assert len(completed) >= 4


def test_engine_gates_pass_for_mock():
    settings = Settings(device="cpu")
    engine = AnalysisEngine(settings=settings)
    report = engine.run("mock", "mock", tier="quick")
    assert report.gates.overall_pass is True


def test_engine_skip_analyzers():
    settings = Settings(device="cpu")
    engine = AnalysisEngine(settings=settings)
    report = engine.run("mock", "mock", tier="quick", skip_analyzers=["logit_divergence"])
    assert "logit_divergence" not in report.analyzer_results


def test_engine_has_insights():
    settings = Settings(device="cpu")
    engine = AnalysisEngine(settings=settings)
    report = engine.run("mock", "mock", tier="quick")
    assert isinstance(report.insights, list)


def test_engine_summary():
    settings = Settings(device="cpu")
    engine = AnalysisEngine(settings=settings)
    report = engine.run("mock", "mock", tier="quick")
    summary = report.summary
    assert "mock" in summary
    assert "quick" in summary
