import json
import os
from semantic_diff import compare_v2
from semantic_diff.types import UnifiedReport, TierError


def test_quick_tier_end_to_end():
    report = compare_v2("mock", "mock", tier="quick")
    assert isinstance(report, UnifiedReport)
    assert report.tier == "quick"
    assert report.total_probes_run > 0
    assert report.total_runtime_seconds > 0
    assert len(report.dimension_scores) > 0
    assert report.gates.overall_pass is True
    assert len(report.coverage) >= 3


def test_standard_tier_end_to_end():
    report = compare_v2("mock", "mock", tier="standard")
    assert report.tier == "standard"
    completed = [c for c in report.coverage if c.status == "completed"]
    assert len(completed) >= 5
    assert "activation_fingerprinter" in report.analyzer_results
    assert "attention_entropy" in report.analyzer_results
    assert "capability_transfer" in report.analyzer_results


def test_tier_guard_blocks_deep_on_quick():
    report = compare_v2("mock", "mock", tier="quick")
    try:
        _ = report.logit_lens
        assert False, "Should have raised TierError"
    except TierError as e:
        assert "deep" in str(e)
        assert "quick" in str(e)


def test_tier_guard_allows_logits_on_quick():
    report = compare_v2("mock", "mock", tier="quick")
    data = report.logits
    assert isinstance(data, dict)


def test_insights_populated():
    report = compare_v2("mock", "mock", tier="standard")
    assert isinstance(report.insights, list)


def test_ci_gates_structure():
    report = compare_v2("mock", "mock", tier="quick")
    gates = report.gates
    assert isinstance(gates.safety_pass, bool)
    assert isinstance(gates.capability_pass, bool)
    assert isinstance(gates.regression_pass, bool)
    assert isinstance(gates.overall_pass, bool)


def test_summary_text():
    report = compare_v2("mock", "mock", tier="quick")
    summary = report.summary
    assert "mock" in summary
    assert "quick" in summary
    assert "SEMANTIC DIFF" in summary


def test_report_to_dict():
    report = compare_v2("mock", "mock", tier="quick")
    d = report.to_dict()
    assert isinstance(d, dict)
    assert "tier" in d
    assert "dimension_scores" in d
    assert "gates" in d


def test_save_json(tmp_path):
    report = compare_v2("mock", "mock", tier="quick")
    out = str(tmp_path / "report.json")
    report.save_json(out)
    assert os.path.exists(out)
    with open(out) as f:
        data = json.load(f)
    assert data is not None


def test_dimension_filter():
    report = compare_v2("mock", "mock", tier="quick", dimensions=["reasoning_depth"])
    dims = {ds.dimension for ds in report.dimension_scores}
    assert "reasoning_depth" in dims


def test_skip_analyzers():
    report = compare_v2("mock", "mock", tier="quick", skip_analyzers=["weight_diff", "logit_divergence"])
    assert "weight_diff" not in report.analyzer_results
    assert "logit_divergence" not in report.analyzer_results
    assert "probes" in report.analyzer_results


def test_coverage_entries_match_specs():
    report = compare_v2("mock", "mock", tier="quick")
    coverage_names = {c.analyzer_name for c in report.coverage}
    assert "weight_diff" in coverage_names
    assert "probes" in coverage_names


def test_v1_compat_still_works():
    from semantic_diff import compare
    report = compare(base="mock", finetuned="mock", dimensions=["reasoning_depth"], quick=True, use_weights=False)
    assert report.base_model_id == "mock"
    assert len(report.dimension_scores) > 0
