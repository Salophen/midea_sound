import numpy as np
import pytest

from xh202615.sv_new_dev import (
    build_conflict_aware_oof_membership,
    multi_enrollment_score_features,
    parse_himia_cw_filename,
    parse_long_textgrid,
    stable_balanced_fold_map,
    validate_conflict_aware_oof,
    validate_registry_fold_isolation,
)


def test_parse_himia_cw_filename_without_inventing_session() -> None:
    result = parse_himia_cw_filename("0034_M02_01_slow_0461.wav")
    assert result == {
        "speaker": "0034", "device": "M02_01", "speed": "slow",
        "utterance": "0461", "channel": "01",
    }
    assert parse_himia_cw_filename("bad.wav") is None


def test_balanced_fold_map_is_deterministic_and_balanced() -> None:
    speakers = [f"d::s{index}" for index in range(13)]
    first = stable_balanced_fold_map(speakers, fold_count=5, salt="fixed")
    second = stable_balanced_fold_map(list(reversed(speakers)), fold_count=5, salt="fixed")
    assert first == second
    counts = [list(first.values()).count(fold) for fold in range(5)]
    assert max(counts) - min(counts) <= 1


def test_multi_enrollment_features_keep_individual_score_information() -> None:
    enrollment = np.asarray([[1.0, 0.0], [0.8, 0.2], [0.6, 0.4]])
    values = multi_enrollment_score_features(enrollment, np.asarray([1.0, 0.0]))
    assert values["max_similarity"] >= values["median_similarity"]
    assert values["median_similarity"] >= values["min_similarity"]
    assert values["similarity_range"] > 0.0
    assert values["pairwise_enroll_mean"] > values["pairwise_enroll_min"]


def test_registry_fold_validation_rejects_missing_speaker() -> None:
    result = validate_registry_fold_isolation(
        [{"speaker_key": "d::s1"}, {"speaker_key": "d::s2"}],
        [{"speaker_key": "d::s1", "fold": 0}],
    )
    assert result["pass"] is False
    assert result["missing_speakers"] == ["d::s2"]


def test_parse_long_textgrid_keeps_only_labeled_intervals() -> None:
    value = '''File type = "ooTextFile"
Object class = "TextGrid"
    item [1]:
        class = "IntervalTier"
        name = "P0001"
        intervals [1]:
            xmin = 0
            xmax = 1.25
            text = ""
        intervals [2]:
            xmin = 1.25
            xmax = 2.5
            text = "你说""好""。"
'''
    assert parse_long_textgrid(value) == [{
        "speaker_id": "P0001", "interval_index": 2,
        "start": 1.25, "end": 2.5, "text": '你说"好"。',
    }]


def test_parse_long_textgrid_rejects_non_positive_interval() -> None:
    value = '''name = "P0001"
intervals [1]:
xmin = 2
xmax = 2
text = "无效"
'''
    with pytest.raises(ValueError, match="non-positive"):
        parse_long_textgrid(value)


def test_conflict_aware_oof_excludes_uncertain_counterpart_dataset() -> None:
    registry = [
        {"speaker_key": "himia::a", "dataset": "himia"},
        {"speaker_key": "himia::b", "dataset": "himia"},
        {"speaker_key": "cw::a", "dataset": "hi_mia_cw"},
        {"speaker_key": "cw::b", "dataset": "hi_mia_cw"},
        {"speaker_key": "magic::a", "dataset": "magicdata"},
        {"speaker_key": "magic::b", "dataset": "magicdata"},
    ]
    assignments = [
        {"speaker_key": row["speaker_key"], "fold": index % 2}
        for index, row in enumerate(registry)
    ]
    pairs = [("himia", "hi_mia_cw")]
    units, membership = build_conflict_aware_oof_membership(
        registry, assignments, conflict_pairs=pairs
    )
    validation = validate_conflict_aware_oof(
        registry, units, membership, conflict_pairs=pairs
    )
    assert validation["pass"] is True
    himia_units = {
        row["unit_id"] for row in units if row["validation_dataset"] == "himia"
    }
    assert not [
        row for row in membership
        if row["unit_id"] in himia_units
        and row["speaker_dataset"] == "hi_mia_cw"
        and row["role"] == "train"
    ]
