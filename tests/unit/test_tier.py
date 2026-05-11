import pytest
from semantic_diff.core.tier import Tier, get_analyzers_for_tier, TIER_ORDER


def test_tier_order():
    assert TIER_ORDER["quick"] < TIER_ORDER["standard"] < TIER_ORDER["deep"]


def test_quick_tier_analyzers():
    analyzers = get_analyzers_for_tier("quick")
    names = [a.name for a in analyzers]
    assert "weight_diff" in names
    assert "logit_divergence" in names
    assert "probes" in names
    assert "activation_fingerprinter" not in names


def test_standard_superset_of_quick():
    quick = {a.name for a in get_analyzers_for_tier("quick")}
    standard = {a.name for a in get_analyzers_for_tier("standard")}
    assert quick.issubset(standard)


def test_deep_superset_of_standard():
    standard = {a.name for a in get_analyzers_for_tier("standard")}
    deep = {a.name for a in get_analyzers_for_tier("deep")}
    assert standard.issubset(deep)


def test_invalid_tier_raises():
    with pytest.raises(ValueError, match="Unknown tier"):
        get_analyzers_for_tier("ultra")
