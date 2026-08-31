"""Reproducible experiment freeze manifests."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Mapping, Sequence


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inventory_files(repo_root: Path, relative_paths: Sequence[str]) -> Mapping[str, Mapping[str, object]]:
    root = Path(repo_root).resolve(strict=True)
    inventory = {}
    for relative in sorted(set(relative_paths)):
        path = (root / relative).resolve(strict=True)
        path.relative_to(root)
        if not path.is_file():
            raise ValueError(f"freeze target is not a file: {relative}")
        inventory[relative] = {"size_bytes": path.stat().st_size, "sha256": sha256_file(path)}
    return inventory
