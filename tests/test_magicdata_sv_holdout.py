from xh202615.magicdata_sv_holdout import condition_rows, select_speaker_protocol


def _row(speaker: str, index: int) -> dict[str, str]:
    utterance = f"{speaker}_{index}.wav"
    return {
        "speaker_id": speaker,
        "utterance_id": utterance,
        "path": f"raw/{speaker}/{utterance}",
        "transcript": "打开空调",
        "experiment_split": "unused",
        "header_valid": "True",
        "command_like_candidate": "True",
    }


def test_protocol_is_balanced_and_has_no_enrollment_overlap() -> None:
    rows = [_row(speaker, index) for speaker in ("a", "b", "c") for index in range(8)]
    pairs = select_speaker_protocol(
        rows, enroll_per_speaker=2, tests_per_speaker=3, salt="locked"
    )
    assert len(pairs) == 18
    assert sum(row["label"] == "target" for row in pairs) == 9
    for row in pairs:
        assert row["test_utterance_id"] not in row["enrollment_utterance_ids"].split("|")
        assert (row["owner_speaker_id"] == row["test_speaker_id"]) == (row["label"] == "target")


def test_conditions_reference_synthetic_without_materializing() -> None:
    trial = {
        "pair_id": "p1", "test_utterance_id": "u.wav", "test_path": "raw/u.wav"
    }
    assets = {"real_rir": ["real.wav"], "simulated_rir": ["sim.wav"], "noise": ["noise.wav"]}
    rows = condition_rows(
        [trial], assets=assets, conditions=["clean", "real_rir_noise_5db"], salt="x"
    )
    assert rows[0]["materialized"] is True
    assert rows[1]["materialized"] is False
    assert rows[1]["rir_path"] == "real.wav"
    assert rows[1]["noise_path"] == "noise.wav"
