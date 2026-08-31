"""Leakage-safe public ASR data preparation for the R97 training reset.

The input metadata remains auditable, while the emitted FunASR manifests carry
only fields consumed by FunASR.  Speaker, command-template, and augmentation
parent relationships are collapsed into connected components before splitting;
therefore none of those identities can cross train/valid/test boundaries.
"""

from __future__ import annotations

import hashlib
import json
import math
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


_SCHEMA_VERSION = "r97_public_asr_bundle_v1"
_SPLITS = ("train", "valid", "test")
_SAMPLING_CLASSES = frozenset({"general", "command", "hard"})
_ROW_KEYS = frozenset(
    {
        "key",
        "source",
        "target",
        "dataset",
        "speaker_id",
        "template_group",
        "parent_id",
        "augmentation_id",
        "sampling_class",
        "source_len",
        "target_len",
    }
)


def _canonical(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _digest(value: object) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normalize_text(value: str) -> str:
    text = unicodedata.normalize("NFKC", value).strip()
    if not text:
        raise ValueError("target is empty after normalization")
    return text


@dataclass(frozen=True)
class PublicAsrRow:
    key: str
    source: Path
    target: str
    dataset: str
    speaker_id: str
    template_group: str
    parent_id: str
    augmentation_id: str
    sampling_class: str
    source_len: int
    target_len: int


@dataclass(frozen=True)
class PublicAsrBundle:
    root: Path
    train_manifest: Path
    valid_manifest: Path
    test_manifest: Path
    audit_manifest: Path
    summary_path: Path
    summary_sha256: str
    row_counts: Mapping[str, int]


class _UnionFind:
    def __init__(self, keys: Iterable[str]) -> None:
        self.parent = {key: key for key in keys}

    def find(self, key: str) -> str:
        parent = self.parent[key]
        if parent != key:
            self.parent[key] = self.find(parent)
        return self.parent[key]

    def union(self, left: str, right: str) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root != right_root:
            if left_root > right_root:
                left_root, right_root = right_root, left_root
            self.parent[right_root] = left_root


def load_public_rows(path: Path) -> tuple[PublicAsrRow, ...]:
    """Load the strict R97 source metadata JSONL without changing the filesystem."""
    path = Path(path)
    rows: list[PublicAsrRow] = []
    seen_keys: set[str] = set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSONL at {path}:{line_number}") from exc
        if not isinstance(raw, dict) or frozenset(raw) != _ROW_KEYS:
            raise ValueError(f"invalid metadata keys at {path}:{line_number}")
        string_fields = _ROW_KEYS - {"source_len", "target_len"}
        if any(not isinstance(raw[key], str) or not raw[key].strip() for key in string_fields):
            raise ValueError(f"empty or non-string metadata at {path}:{line_number}")
        if raw["key"] in seen_keys:
            raise ValueError(f"duplicate key {raw['key']!r}")
        if "__repeat" in raw["key"]:
            raise ValueError(f"reserved key suffix at {path}:{line_number}")
        seen_keys.add(raw["key"])
        if raw["sampling_class"] not in _SAMPLING_CLASSES:
            raise ValueError(f"invalid sampling_class at {path}:{line_number}")
        for length_key in ("source_len", "target_len"):
            value = raw[length_key]
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{length_key} must be a positive integer at {path}:{line_number}")
        target = _normalize_text(raw["target"])
        if raw["target_len"] != len(target):
            raise ValueError(f"target_len mismatch at {path}:{line_number}")
        rows.append(
            PublicAsrRow(
                key=raw["key"],
                source=Path(raw["source"]),
                target=target,
                dataset=raw["dataset"],
                speaker_id=raw["speaker_id"],
                template_group=raw["template_group"],
                parent_id=raw["parent_id"],
                augmentation_id=raw["augmentation_id"],
                sampling_class=raw["sampling_class"],
                source_len=raw["source_len"],
                target_len=raw["target_len"],
            )
        )
    if not rows:
        raise ValueError("public metadata is empty")
    return tuple(rows)


def _validate_policy(
    rows: Sequence[PublicAsrRow],
    *,
    public_root: Path,
    allowed_datasets: Sequence[str],
    forbidden_source_fragments: Sequence[str],
) -> None:
    resolved_root = Path(public_root).resolve(strict=True)
    allowed = frozenset(allowed_datasets)
    if not allowed:
        raise ValueError("allowed_datasets is empty")
    forbidden = tuple(item.casefold().replace("\\", "/") for item in forbidden_source_fragments)
    seen_sources: set[Path] = set()
    for row in rows:
        if row.dataset not in allowed:
            raise ValueError(f"dataset is not approved: {row.dataset!r}")
        source = row.source.resolve(strict=True)
        try:
            source.relative_to(resolved_root)
        except ValueError as exc:
            raise ValueError(f"audio source escapes public root: {row.key!r}") from exc
        rendered = source.as_posix().casefold()
        if any(fragment in rendered for fragment in forbidden):
            raise ValueError(f"forbidden audio source for key {row.key!r}")
        if source in seen_sources:
            raise ValueError(f"audio source is reused by multiple keys: {source}")
        seen_sources.add(source)


def _connected_components(rows: Sequence[PublicAsrRow]) -> tuple[tuple[str, ...], ...]:
    union_find = _UnionFind(row.key for row in rows)
    identities: dict[tuple[str, str], str] = {}
    for row in rows:
        identity_values = [("speaker", row.speaker_id), ("parent", row.parent_id)]
        if row.sampling_class != "general":
            identity_values.append(("template", row.template_group))
        for identity in identity_values:
            prior = identities.setdefault(identity, row.key)
            union_find.union(prior, row.key)
    components: dict[str, list[str]] = {}
    for row in rows:
        components.setdefault(union_find.find(row.key), []).append(row.key)
    return tuple(sorted((tuple(sorted(keys)) for keys in components.values()), key=lambda keys: keys[0]))


def assign_public_splits(
    rows: Sequence[PublicAsrRow], *, seed: int, split_ratios: Mapping[str, float]
) -> dict[str, str]:
    """Assign connected identity components to deterministic train/valid/test splits."""
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if set(split_ratios) != set(_SPLITS):
        raise ValueError("split_ratios must contain train, valid and test")
    if any(not isinstance(split_ratios[name], (int, float)) or split_ratios[name] <= 0 for name in _SPLITS):
        raise ValueError("split ratios must be positive")
    ratio_total = sum(float(split_ratios[name]) for name in _SPLITS)
    if not math.isclose(ratio_total, 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError("split ratios must sum to 1")

    components = _connected_components(rows)
    if len(components) < len(_SPLITS):
        raise ValueError("fewer than three identity components cannot form disjoint splits")
    row_count = len(rows)
    target = {name: row_count * float(split_ratios[name]) for name in _SPLITS}
    counts = {name: 0 for name in _SPLITS}
    component_split: dict[tuple[str, ...], str] = {}
    ordered = sorted(
        components,
        key=lambda keys: (-len(keys), hashlib.sha256(f"{seed}\0{keys[0]}".encode()).hexdigest()),
    )
    for index, component in enumerate(ordered):
        remaining_components = len(ordered) - index
        empty_splits = [name for name in _SPLITS if counts[name] == 0]
        candidates = empty_splits if remaining_components == len(empty_splits) else list(_SPLITS)
        chosen = min(
            candidates,
            key=lambda name: (
                counts[name] / target[name],
                hashlib.sha256(f"{seed}\0{name}\0{component[0]}".encode()).hexdigest(),
            ),
        )
        component_split[component] = chosen
        counts[chosen] += len(component)
    assignments = {key: split for component, split in component_split.items() for key in component}
    if set(assignments) != {row.key for row in rows} or any(counts[name] == 0 for name in _SPLITS):
        raise AssertionError("split assignment is incomplete")
    return assignments


def _funasr_row(row: PublicAsrRow) -> dict[str, object]:
    return {
        "key": row.key,
        "source": str(row.source.resolve(strict=True)),
        "target": row.target,
        "source_len": row.source_len,
        "target_len": row.target_len,
    }


def _render_jsonl(rows: Sequence[Mapping[str, Any]]) -> str:
    return "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)


def build_public_asr_bundle(
    metadata_path: Path,
    public_root: Path,
    output_root: Path,
    *,
    seed: int,
    split_ratios: Mapping[str, float],
    allowed_datasets: Sequence[str],
    forbidden_source_fragments: Sequence[str],
    sampling_repeats: Mapping[str, int],
) -> PublicAsrBundle:
    """Validate, split, and immutably publish an auditable R97 FunASR bundle."""
    output_root = Path(output_root)
    if output_root.exists():
        raise FileExistsError(output_root)
    if set(sampling_repeats) != set(_SAMPLING_CLASSES):
        raise ValueError("sampling_repeats must cover general, command and hard")
    if any(isinstance(value, bool) or not isinstance(value, int) or value < 1 or value > 8 for value in sampling_repeats.values()):
        raise ValueError("sampling repeats must be integers in [1, 8]")

    rows = load_public_rows(metadata_path)
    _validate_policy(
        rows,
        public_root=public_root,
        allowed_datasets=allowed_datasets,
        forbidden_source_fragments=forbidden_source_fragments,
    )
    assignments = assign_public_splits(rows, seed=seed, split_ratios=split_ratios)
    by_key = {row.key: row for row in rows}
    rendered: dict[str, list[dict[str, object]]] = {name: [] for name in _SPLITS}
    audit_rows: list[dict[str, object]] = []
    for key in sorted(by_key):
        row = by_key[key]
        split = assignments[key]
        repeat = sampling_repeats[row.sampling_class] if split == "train" else 1
        for repeat_index in range(repeat):
            item = _funasr_row(row)
            if repeat > 1:
                item["key"] = f"{row.key}__repeat{repeat_index}"
            rendered[split].append(item)
        audit_rows.append(
            {
                "key": row.key,
                "split": split,
                "dataset": row.dataset,
                "speaker_id": row.speaker_id,
                "template_group": row.template_group,
                "parent_id": row.parent_id,
                "augmentation_id": row.augmentation_id,
                "sampling_class": row.sampling_class,
                "sampling_repeat": repeat,
                "source_sha256": _sha_file(row.source.resolve(strict=True)),
            }
        )

    output_root.mkdir(parents=True, exist_ok=False)
    manifest_paths = {name: output_root / f"{name}.jsonl" for name in _SPLITS}
    for name, path in manifest_paths.items():
        path.write_text(_render_jsonl(rendered[name]), encoding="utf-8", newline="\n")
    audit_path = output_root / "audit.jsonl"
    audit_path.write_text(_render_jsonl(audit_rows), encoding="utf-8", newline="\n")
    summary_path = output_root / "summary.json"
    summary: dict[str, Any] = {
        "schema_version": _SCHEMA_VERSION,
        "policy": "public_and_independent_only",
        "seed": seed,
        "source_metadata_sha256": _sha_file(Path(metadata_path)),
        "public_root": str(Path(public_root).resolve(strict=True)),
        "row_counts": {name: len(rendered[name]) for name in _SPLITS},
        "unique_row_counts": {
            name: sum(assignments[row.key] == name for row in rows) for name in _SPLITS
        },
        "sampling_repeats": dict(sorted(sampling_repeats.items())),
        "manifest_sha256": {name: _sha_file(path) for name, path in manifest_paths.items()},
        "audit_sha256": _sha_file(audit_path),
        "assignment_sha256": _digest(dict(sorted(assignments.items()))),
        "allowed_datasets": sorted(set(allowed_datasets)),
    }
    summary_sha256 = _digest(summary)
    summary["summary_sha256"] = summary_sha256
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return PublicAsrBundle(
        root=output_root,
        train_manifest=manifest_paths["train"],
        valid_manifest=manifest_paths["valid"],
        test_manifest=manifest_paths["test"],
        audit_manifest=audit_path,
        summary_path=summary_path,
        summary_sha256=summary_sha256,
        row_counts=summary["row_counts"],
    )
