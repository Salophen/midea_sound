from pathlib import Path

import pytest

from xh202615.experiment_freeze import inventory_files


def test_inventory_files_hashes_only_files_below_root(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("stable")
    inventory = inventory_files(tmp_path, ["a.txt"])
    assert inventory["a.txt"]["size_bytes"] == 6
    assert len(inventory["a.txt"]["sha256"]) == 64
    with pytest.raises((ValueError, FileNotFoundError)):
        inventory_files(tmp_path, ["../outside.txt"])
