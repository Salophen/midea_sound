from pathlib import Path

from xh202615.public_data_inventory import (
    assign_speaker_splits,
    classify_rirs_path,
    magic_text_features,
    parse_himia_filename,
)


def test_parse_himia_filename() -> None:
    parsed = parse_himia_filename("SV0255_2_00_F0021.wav")
    assert parsed == {
        "speaker": "SV0255",
        "point": "2",
        "mic": "00",
        "speed": "F",
        "utterance": "0021",
    }
    assert parse_himia_filename("bad.wav") is None


def test_magic_features_distinguish_short_from_command_like() -> None:
    assert magic_text_features("请打开空调")["command_like_candidate"] is True
    plain = magic_text_features("今天我们一起回家")
    assert plain["short_zh_candidate"] is True
    assert plain["command_like_candidate"] is False


def test_speaker_split_is_stable_and_disjoint() -> None:
    speakers = [f"s{index:02d}" for index in range(20)]
    first = assign_speaker_splits(speakers)
    second = assign_speaker_splits(reversed(speakers))
    assert first == second
    assert list(first.values()).count("public_train") == 14
    assert list(first.values()).count("public_validation") == 3
    assert list(first.values()).count("public_test") == 3


def test_rirs_classification() -> None:
    background = frozenset({"noise-free-sound-0001"})
    point = classify_rirs_path(Path("pointsource_noises/noise-free-sound-0001.wav"), background)
    assert point["asset_subtype"] == "point_source_noise"
    assert point["noise_class"] == "background"
    simulated = classify_rirs_path(
        Path("simulated_rirs/smallroom/Room001/Room001-00001.wav"), background
    )
    assert simulated["asset_subtype"] == "simulated_rir"
    assert simulated["logical_group"] == "smallroom/Room001"
    air = classify_rirs_path(
        Path("real_rirs_isotropic_noises/air_type1_air_binaural_room.wav"), background
    )
    assert air["asset_subtype"] == "real_rir"
