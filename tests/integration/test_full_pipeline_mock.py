from semantic_diff import compare

def test_compare_mock():
    report = compare(base="mock", finetuned="mock", dimensions=["reasoning_depth"], quick=True, use_weights=False)
    assert report is not None
    assert report.base_model_id == "mock"
    assert report.finetuned_model_id == "mock"
    assert len(report.dimension_scores) > 0
