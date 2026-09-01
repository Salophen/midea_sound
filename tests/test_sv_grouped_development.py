import pytest

from xh202615.sv_grouped_development import (
    assert_development_boundary,
    source_group_error_metrics,
    promotion_subgroup_audit,
    speaker_fold_map,
    validate_source_groups,
    fit_threshold_policy,
    thresholds_for_row,
    balanced_training_weights,
)


def _row(condition="clean", *, split="public_train", label="target"):
    return {
        "split": split,
        "owner_speaker_id": "owner-1",
        "test_utterance_id": "utt-1",
        "label": label,
        "label_value": 1 if label == "target" else 0,
        "condition": condition,
        "conditioned_test_path": f"data/synthetic/{condition}/utt-1.wav",
        "score": 0.5,
        "low_threshold": 0.2,
        "high_threshold": 0.4,
    }


def test_speaker_folds_are_deterministic_and_speaker_disjoint() -> None:
    first = speaker_fold_map([f"s{value}" for value in range(14)], fold_count=7, salt="fixed")
    second = speaker_fold_map([f"s{value}" for value in reversed(range(14))], fold_count=7, salt="fixed")
    assert first == second
    assert set(first.values()) == set(range(7))


def test_development_boundary_rejects_holdout_and_wrong_split() -> None:
    assert_development_boundary(
        [_row()], allowed_split="public_train", forbidden_fragments=("alimeeting",)
    )
    with pytest.raises(ValueError, match="forbidden"):
        bad = _row()
        bad["conditioned_test_path"] = "data/raw_public/alimeeting_v1/a.wav"
        assert_development_boundary(
            [bad], allowed_split="public_train", forbidden_fragments=("alimeeting",)
        )
    with pytest.raises(ValueError, match="unexpected development split"):
        assert_development_boundary(
            [_row(split="public_test")],
            allowed_split="public_train",
            forbidden_fragments=("alimeeting",),
        )


def test_source_group_requires_complete_condition_set() -> None:
    rows = [_row("clean"), _row("noise")]
    assert validate_source_groups(rows, expected_conditions=("clean", "noise")) == 1
    with pytest.raises(ValueError, match="condition set"):
        validate_source_groups(rows[:1], expected_conditions=("clean", "noise"))


def test_source_group_errors_count_once_across_conditions() -> None:
    rows = [_row("clean", label="nontarget"), _row("noise", label="nontarget")]
    result = source_group_error_metrics(rows)
    assert result["nontarget_source_groups"] == 1
    assert result["any_condition_confident_false_accept_rate"] == 1.0


def test_promotion_subgroup_audit_rejects_missing_class() -> None:
    target = {**_row(), "meeting_id": "m1", "source_group_id": "t1", "owner_id": "o1"}
    nontarget = {
        **_row(label="nontarget"), "meeting_id": "m2",
        "source_group_id": "n1", "owner_id": "o1",
    }
    result = promotion_subgroup_audit([target, nontarget], subgroup_field="meeting_id")
    assert result["pass"] is False
    assert result["subgroups"]["m1"]["issues"] == ["INSUFFICIENT_NONTARGET_SOURCE_GROUPS"]


def test_short_snr_policy_uses_observable_four_bins() -> None:
    rows = []
    for duration in (1.0, 2.0):
        for snr in (5.0, 25.0):
            for label, score in ((0, 0.1), (1, 0.8)):
                for index in range(100):
                    rows.append({
                        "score": score + index * 1e-5,
                        "label_value": label,
                        "snr_proxy_db": snr,
                        "speech_duration": duration,
                    })
    model = fit_threshold_policy(
        rows, score_field="score", policy="short_snr4",
        max_confident_error=0.01, confidence=0.95,
    )
    assert set(model["thresholds"]) == {
        "short:low_snr", "short:high_snr", "long:low_snr", "long:high_snr"
    }
    assert thresholds_for_row(model, rows[0])[0] < thresholds_for_row(model, rows[0])[1]


def test_balanced_weights_prevent_augmented_views_and_negatives_from_multiplying_mass() -> None:
    rows = []
    for dataset, speaker, view_count in (("a", "a1", 1), ("b", "b1", 3)):
        for view_index in range(view_count):
            for label, owners in (("target", 1), ("nontarget", 5)):
                for owner in range(owners):
                    rows.append({
                        "dataset": dataset,
                        "test_speaker_id": speaker,
                        "source_group_id": f"{speaker}:g1",
                        "view_id": f"{speaker}:v{view_index}",
                        "label": label,
                        "owner_speaker_id": f"{dataset}:o{owner}",
                    })
    weights = balanced_training_weights(rows)
    assert sum(row["sample_weight"] for row in weights) == pytest.approx(1.0)
    for dataset in ("a", "b"):
        assert sum(
            weight["sample_weight"] for row, weight in zip(rows, weights)
            if row["dataset"] == dataset
        ) == pytest.approx(0.5)
    for label in ("target", "nontarget"):
        assert sum(
            weight["sample_weight"] for row, weight in zip(rows, weights)
            if row["label"] == label
        ) == pytest.approx(0.5)


def test_balanced_weights_namespace_speakers_and_groups_by_dataset() -> None:
    rows = []
    for dataset, group_count in (("a", 1), ("b", 2)):
        for group_index in range(group_count):
            for label in ("target", "nontarget"):
                rows.append({
                    "dataset": dataset,
                    "test_speaker_id": "shared-speaker-name",
                    "source_group_id": f"shared-group-{group_index}",
                    "view_id": f"shared-view-{group_index}",
                    "label": label,
                    "owner_speaker_id": "shared-owner-name",
                })
    weights = balanced_training_weights(rows)
    for dataset in ("a", "b"):
        assert sum(
            weight["sample_weight"] for row, weight in zip(rows, weights)
            if row["dataset"] == dataset
        ) == pytest.approx(0.5)


def test_balanced_weights_reject_incomplete_pair_view() -> None:
    with pytest.raises(ValueError, match="lacks target/nontarget"):
        balanced_training_weights([{
            "dataset": "a",
            "test_speaker_id": "s1",
            "source_group_id": "g1",
            "view_id": "v1",
            "label": "target",
            "owner_speaker_id": "s1",
        }])
