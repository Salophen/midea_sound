from __future__ import annotations


def test_r94_recipe_is_fixed_and_sources_are_unique():
    from scripts.r94_multisource_confusion_candidates_oof import RECIPE, SOURCES

    assert RECIPE == {
        "max_phrase": 4,
        "min_count": 2,
        "purity": 0.7,
        "min_margin": 1,
    }
    assert len(SOURCES) == len(set(SOURCES)) == 13
