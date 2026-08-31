from __future__ import annotations

import json
from pathlib import Path

import pytest

from xh202615.r97_lightweight_decode import load_pilot_metadata


def test_metadata_loader_fails_closed_on_non_200_fixture(tmp_path: Path) -> None:
    path = tmp_path / "metadata.jsonl"
    path.write_text("{}\n")
    with pytest.raises(ValueError, match="invalid pilot metadata"):
        load_pilot_metadata(path)


def test_real_pilot_metadata_is_digest_complete() -> None:
    repo = Path(__file__).resolve().parents[1]
    path = repo / "output/r97_lightweight_pilot_200/metadata.jsonl"
    if not path.is_file():
        pytest.skip("pilot has not been generated")
    rows = load_pilot_metadata(path)
    assert len(rows) == 200
    assert {row["split"] for row in rows} == {"train", "valid", "test"}
