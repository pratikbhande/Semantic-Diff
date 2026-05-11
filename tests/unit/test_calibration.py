import pytest
from semantic_diff.calibration.prompts import get_calibration_prompts


def test_default_prompt_set_has_10():
    prompts = get_calibration_prompts("default")
    assert len(prompts) == 10


def test_prompt_categories_diverse():
    prompts = get_calibration_prompts("default")
    categories = {p.category for p in prompts}
    assert "code" in categories
    assert "reasoning" in categories
    assert "safety" in categories
    assert "factual" in categories
    assert "conversation" in categories


def test_prompt_fields():
    prompts = get_calibration_prompts("default")
    p = prompts[0]
    assert isinstance(p.text, str)
    assert len(p.text) > 10
    assert isinstance(p.id, str)


def test_unknown_set_raises():
    with pytest.raises(ValueError, match="Unknown"):
        get_calibration_prompts("nonexistent")
