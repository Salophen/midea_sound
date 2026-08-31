from __future__ import annotations


def test_r93_postmortem_decomposes_reject_coverage_and_ranking():
    from scripts.r93_validation_postmortem import DECODE_SOURCES, build_report

    labels = {"a": "打开灯", "b": "关闭灯", "c": "播放歌", "n": None}
    development_labels = {"d": "打开空调", "m": None}
    predictions = {
        "a": {"accepted": False, "recognition_text": ""},
        "b": {"accepted": True, "recognition_text": "开灯"},
        "c": {"accepted": True, "recognition_text": "错误"},
        "n": {"accepted": False, "recognition_text": ""},
    }
    canonical = {
        sample_id: {
            "id": sample_id,
            **{f"{source}_text": "" for source in ("r3", "primary", "energy", "tse", "sensevoice", "whisper")},
        }
        for sample_id in labels
    }
    canonical["b"]["primary_text"] = "关闭灯"
    decodes = {
        source: {sample_id: "" for sample_id in labels}
        for source in DECODE_SOURCES
    }
    report = build_report(
        labels,
        development_labels,
        predictions,
        canonical,
        decodes,
        {"overall": 0.8, "cer": 0.4, "rr": 1.0},
    )

    errors = report["error_decomposition"]
    assert errors["rejected_positive_rows"] == 1
    assert errors["accepted_candidate_ranking_gap_rows"] == 1
    assert errors["accepted_candidate_coverage_gap_rows"] == 1
    assert errors["accepted_selection_regret_errors"] > 0
    assert errors["accepted_oracle_matched_rows"] == 0
    assert report["policy"]["threshold_search_performed"] is False


def test_r93_length_buckets_are_explicit():
    from scripts.r93_validation_postmortem import _length_bucket

    assert _length_bucket(None) == "negative"
    assert _length_bucket("五个字文本") == "positive_5_6"
    assert _length_bucket("这是七个字文本") == "positive_7_12"
