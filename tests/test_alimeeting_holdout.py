from pathlib import Path

import pytest

from xh202615.alimeeting_holdout import (
    TextGridInterval,
    deterministic_select,
    overlap_ratio,
    parse_textgrid,
    select_owner_speakers,
    subtract_overlaps,
)


def test_parse_textgrid_long_form(tmp_path: Path) -> None:
    source = tmp_path / "sample.TextGrid"
    source.write_text(
        '''File type = "ooTextFile"\nObject class = "TextGrid"\n\n'''
        '''xmin = 0\nxmax = 3.0\ntiers? <exists>\nsize = 1\nitem []:\n'''
        '''  item [1]:\n    class = "IntervalTier"\n    name = "N_SPK1"\n'''
        '''    xmin = 0\n    xmax = 3.0\n    intervals: size = 1\n'''
        '''    intervals [1]:\n      xmin = 0.5\n      xmax = 2.5\n      text = "hello"\n''',
        encoding="utf-8",
    )
    parsed = parse_textgrid(source)
    assert parsed.xmax == 3.0
    assert parsed.tiers["N_SPK1"][0].duration == 2.0


def test_overlap_ratio_uses_union_not_double_count() -> None:
    segment = TextGridInterval("a", 1, 0.0, 4.0, "x")
    others = [
        TextGridInterval("b", 1, 1.0, 3.0, "y"),
        TextGridInterval("c", 1, 2.0, 4.0, "z"),
    ]
    assert overlap_ratio(segment, others) == pytest.approx(0.75)


def test_deterministic_selection_is_order_independent() -> None:
    rows = [{"segment_id": value} for value in ("a", "b", "c")]
    assert deterministic_select(rows, count=2, salt="fixed") == deterministic_select(
        list(reversed(rows)), count=2, salt="fixed"
    )


def test_owner_selection_round_robins_meetings() -> None:
    selected = select_owner_speakers(
        {"m1": ["a", "b"], "m2": ["c", "d"], "m3": ["e", "f"]},
        count=3,
        salt="fixed",
    )
    assert len(selected) == 3
    assert len({"m1" if value in {"a", "b"} else "m2" if value in {"c", "d"} else "m3" for value in selected}) == 3


def test_subtract_overlaps_keeps_only_guarded_single_speaker_pieces() -> None:
    segment = TextGridInterval("a", 1, 0.0, 8.0, "x")
    other = TextGridInterval("b", 1, 3.0, 5.0, "y")
    pieces = subtract_overlaps(
        segment, [other], minimum_duration=1.5, guard_seconds=0.1
    )
    assert pieces[0] == pytest.approx((0.0, 2.9))
    assert pieces[1] == pytest.approx((5.1, 8.0))
