"""Model-independent AliMeeting inventory and SV holdout protocol helpers."""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence


MEETING_RE = re.compile(r"(R\d+_M\d+)")
SPEAKER_RE = re.compile(r"SPK\d+")
ARRAY_RE = re.compile(r"MS\d+")


@dataclass(frozen=True)
class TextGridInterval:
    tier: str
    index: int
    start: float
    end: float
    text: str

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass(frozen=True)
class TextGrid:
    path: Path
    xmin: float
    xmax: float
    tiers: Mapping[str, tuple[TextGridInterval, ...]]


def stable_digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def meeting_id(path_or_name: str | Path) -> str:
    match = MEETING_RE.search(Path(path_or_name).name)
    if match is None:
        raise ValueError(f"cannot parse meeting ID: {path_or_name}")
    return match.group(1)


def speaker_id(path_or_name: str | Path) -> str:
    match = SPEAKER_RE.search(Path(path_or_name).name)
    if match is None:
        raise ValueError(f"cannot parse speaker ID: {path_or_name}")
    return match.group(0)


def array_id(path_or_name: str | Path) -> str:
    match = ARRAY_RE.search(Path(path_or_name).name)
    if match is None:
        raise ValueError(f"cannot parse microphone-array ID: {path_or_name}")
    return match.group(0)


def _quoted_value(line: str) -> str:
    value = line.split("=", 1)[1].strip()
    if len(value) < 2 or not (value.startswith('"') and value.endswith('"')):
        raise ValueError(f"invalid TextGrid quoted value: {line}")
    return value[1:-1].replace('""', '"')


def parse_textgrid(path: Path) -> TextGrid:
    """Parse the long Praat TextGrid form used by AliMeeting."""
    path = Path(path)
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    top_xmin = None
    top_xmax = None
    current_tier = None
    tiers: dict[str, list[TextGridInterval]] = {}
    pending: dict[str, object] | None = None
    seen_item = False
    for raw in lines:
        line = raw.strip()
        if re.fullmatch(r"item \[\d+\]:", line):
            seen_item = True
            current_tier = None
            pending = None
            continue
        if not seen_item and line.startswith("xmin =") and top_xmin is None:
            top_xmin = float(line.split("=", 1)[1])
            continue
        if not seen_item and line.startswith("xmax =") and top_xmax is None:
            top_xmax = float(line.split("=", 1)[1])
            continue
        if line.startswith("name ="):
            current_tier = _quoted_value(line)
            tiers.setdefault(current_tier, [])
            continue
        match = re.fullmatch(r"intervals \[(\d+)\]:", line)
        if match:
            if current_tier is None:
                raise ValueError(f"interval outside tier: {path}")
            pending = {"index": int(match.group(1))}
            continue
        if pending is None:
            continue
        if line.startswith("xmin ="):
            pending["start"] = float(line.split("=", 1)[1])
        elif line.startswith("xmax ="):
            pending["end"] = float(line.split("=", 1)[1])
        elif line.startswith("text ="):
            pending["text"] = _quoted_value(line)
            required = {"index", "start", "end", "text"}
            if set(pending) != required:
                raise ValueError(f"incomplete interval in {path}: {pending}")
            tiers[current_tier].append(TextGridInterval(
                tier=current_tier,
                index=int(pending["index"]),
                start=float(pending["start"]),
                end=float(pending["end"]),
                text=str(pending["text"]),
            ))
            pending = None
    if top_xmin is None or top_xmax is None or not tiers:
        raise ValueError(f"invalid or empty TextGrid: {path}")
    return TextGrid(
        path=path,
        xmin=top_xmin,
        xmax=top_xmax,
        tiers={name: tuple(values) for name, values in tiers.items()},
    )


def interval_union_duration(intervals: Iterable[tuple[float, float]]) -> float:
    ordered = sorted((float(start), float(end)) for start, end in intervals if end > start)
    if not ordered:
        return 0.0
    total = 0.0
    left, right = ordered[0]
    for start, end in ordered[1:]:
        if start <= right:
            right = max(right, end)
        else:
            total += right - left
            left, right = start, end
    return total + right - left


def overlap_ratio(
    segment: TextGridInterval,
    other_speaker_intervals: Iterable[TextGridInterval],
) -> float:
    intersections = (
        (max(segment.start, other.start), min(segment.end, other.end))
        for other in other_speaker_intervals
    )
    overlap = interval_union_duration(intersections)
    return overlap / segment.duration if segment.duration > 0 else math.inf


def intervals_overlap(first: TextGridInterval, second: TextGridInterval) -> bool:
    return max(first.start, second.start) < min(first.end, second.end)


def subtract_overlaps(
    segment: TextGridInterval,
    other_speaker_intervals: Iterable[TextGridInterval],
    *,
    minimum_duration: float,
    guard_seconds: float = 0.0,
) -> tuple[tuple[float, float], ...]:
    """Return single-speaker pieces after removing guarded overlap regions."""
    if minimum_duration <= 0 or guard_seconds < 0:
        raise ValueError("invalid overlap-subtraction parameters")
    blocked = []
    for other in other_speaker_intervals:
        start = max(segment.start, other.start - guard_seconds)
        end = min(segment.end, other.end + guard_seconds)
        if end > start:
            blocked.append((start, end))
    merged: list[tuple[float, float]] = []
    for start, end in sorted(blocked):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    pieces = []
    cursor = segment.start
    for start, end in merged:
        if start - cursor >= minimum_duration:
            pieces.append((cursor, start))
        cursor = max(cursor, end)
    if segment.end - cursor >= minimum_duration:
        pieces.append((cursor, segment.end))
    return tuple(pieces)


def deterministic_select(
    rows: Sequence[Mapping[str, object]],
    *,
    count: int,
    salt: str,
    identity_field: str = "segment_id",
) -> tuple[Mapping[str, object], ...]:
    if count <= 0:
        raise ValueError("selection count must be positive")
    if len(rows) < count:
        raise ValueError(f"only {len(rows)} eligible rows for requested {count}")
    ordered = sorted(
        rows,
        key=lambda row: (stable_digest(f"{salt}:{row[identity_field]}"), str(row[identity_field])),
    )
    return tuple(ordered[:count])


def select_owner_speakers(
    speakers_by_meeting: Mapping[str, Sequence[str]], *, count: int, salt: str
) -> tuple[str, ...]:
    """Deterministically round-robin meetings before taking a second speaker."""
    by_meeting = {
        meeting: sorted(values, key=lambda value: (stable_digest(f"{salt}:{meeting}:{value}"), value))
        for meeting, values in speakers_by_meeting.items()
        if values
    }
    meetings = sorted(by_meeting, key=lambda value: (stable_digest(f"{salt}:meeting:{value}"), value))
    selected: list[str] = []
    rank = 0
    while len(selected) < count:
        added = False
        for meeting in meetings:
            values = by_meeting[meeting]
            if rank < len(values):
                selected.append(values[rank])
                added = True
                if len(selected) == count:
                    break
        if not added:
            break
        rank += 1
    if len(selected) != count:
        raise ValueError(f"only {len(selected)} eligible speakers for requested {count}")
    return tuple(selected)
