from semantic_diff import compare_v2


def test_compare_v2_quick():
    report = compare_v2("mock", "mock", tier="quick")
    assert report.tier == "quick"
    assert report.base_model_id == "mock"
    assert report.finetuned_model_id == "mock"
    assert report.gates.overall_pass is True


def test_compare_v2_standard():
    report = compare_v2("mock", "mock", tier="standard")
    assert report.tier == "standard"
    assert len(report.coverage) > 0


def test_compare_v2_skip():
    report = compare_v2("mock", "mock", tier="quick", skip_analyzers=["weight_diff"])
    assert "weight_diff" not in report.analyzer_results


def test_compare_v2_summary():
    report = compare_v2("mock", "mock", tier="quick")
    assert isinstance(report.summary, str)
    assert "mock" in report.summary
