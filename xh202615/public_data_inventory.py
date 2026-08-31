"""Read-only inventory and manifest generation for external public audio data.

This module deliberately knows nothing about ``dataset/datasetA``.  Every
source path must stay below ``data/raw_public`` and every generated artifact is
written below ``data/manifests``.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import unicodedata
import wave
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence


SCHEMA_VERSION = "public_audio_inventory_v1"
HI_MIA_NAME = re.compile(
    r"^(?P<speaker>SV\d{4})_(?P<point>\d+)_(?P<mic>\d{2})_"
    r"(?P<speed>[SNF])(?P<utterance>\d{4})\.wav$"
)
COMMAND_TERMS = (
    "打开",
    "关闭",
    "开启",
    "关掉",
    "播放",
    "暂停",
    "停止",
    "切换",
    "调大",
    "调小",
    "调高",
    "调低",
    "设置",
    "导航",
    "搜索",
    "查询",
    "拨打",
    "打电话",
    "发送",
    "提醒",
    "定时",
    "取消",
    "地图",
    "音乐",
    "歌曲",
    "短信",
    "电话",
    "天气",
    "空调",
    "电视",
)


@dataclass(frozen=True)
class WavInfo:
    sample_rate: int | None
    channels: int | None
    sample_width_bytes: int | None
    frames: int | None
    duration_seconds: float | None
    header_valid: bool
    error: str


def parse_himia_filename(name: str) -> Mapping[str, str] | None:
    match = HI_MIA_NAME.fullmatch(name)
    return match.groupdict() if match else None


def normalize_magic_text(text: str) -> str:
    return unicodedata.normalize("NFKC", text).strip()


def semantic_text(text: str) -> str:
    normalized = normalize_magic_text(text)
    return "".join(
        char
        for char in normalized
        if not char.isspace() and unicodedata.category(char)[0] not in {"P", "Z"}
    )


def magic_text_features(text: str) -> Mapping[str, object]:
    normalized = normalize_magic_text(text)
    compact = semantic_text(normalized)
    cjk_count = sum("\u4e00" <= char <= "\u9fff" for char in compact)
    cjk_ratio = cjk_count / len(compact) if compact else 0.0
    short = 2 <= len(compact) <= 20 and cjk_ratio >= 0.9
    command_like = short and any(term in compact for term in COMMAND_TERMS)
    return {
        "normalized_text": normalized,
        "semantic_char_count": len(compact),
        "cjk_ratio": round(cjk_ratio, 6),
        "short_zh_candidate": short,
        "command_like_candidate": command_like,
    }


def assign_speaker_splits(
    speaker_ids: Iterable[str], *, salt: str = SCHEMA_VERSION
) -> Mapping[str, str]:
    """Make an exact 70/15/15 speaker-disjoint split in stable hash order."""
    unique = sorted(set(speaker_ids))
    if len(unique) < 3:
        raise ValueError("at least three speakers are required")
    ordered = sorted(
        unique,
        key=lambda speaker: (hashlib.sha256(f"{salt}:{speaker}".encode()).hexdigest(), speaker),
    )
    valid_count = max(1, round(len(ordered) * 0.15))
    test_count = max(1, round(len(ordered) * 0.15))
    if valid_count + test_count >= len(ordered):
        valid_count = test_count = 1
    train_count = len(ordered) - valid_count - test_count
    assignments = {}
    for index, speaker in enumerate(ordered):
        if index < train_count:
            split = "public_train"
        elif index < train_count + valid_count:
            split = "public_validation"
        else:
            split = "public_test"
        assignments[speaker] = split
    return assignments


def read_wav_info(path: Path) -> WavInfo:
    try:
        with wave.open(str(path), "rb") as handle:
            rate = handle.getframerate()
            frames = handle.getnframes()
            channels = handle.getnchannels()
            width = handle.getsampwidth()
        return WavInfo(
            sample_rate=rate,
            channels=channels,
            sample_width_bytes=width,
            frames=frames,
            duration_seconds=round(frames / rate, 6) if rate else None,
            header_valid=bool(rate and frames and channels and width),
            error="",
        )
    except (EOFError, OSError, wave.Error) as exc:
        return WavInfo(None, None, None, None, None, False, f"{type(exc).__name__}: {exc}")


def classify_rirs_path(relative: Path, background_noise_ids: frozenset[str]) -> Mapping[str, str]:
    parts = relative.parts
    name = relative.name
    stem = relative.stem
    if parts[0] == "pointsource_noises":
        noise_class = "background" if stem in background_noise_ids else "foreground"
        return {
            "asset_type": "noise",
            "asset_subtype": "point_source_noise",
            "source_corpus": "MUSAN/Freesound",
            "logical_group": stem,
            "noise_class": noise_class,
            "room_size": "",
            "room_id": "",
        }
    if parts[0] == "simulated_rirs":
        room_size = parts[1]
        room_id = parts[2]
        return {
            "asset_type": "rir",
            "asset_subtype": "simulated_rir",
            "source_corpus": "simulated",
            "logical_group": f"{room_size}/{room_id}",
            "noise_class": "",
            "room_size": room_size,
            "room_id": room_id,
        }
    if parts[0] != "real_rirs_isotropic_noises":
        raise ValueError(f"unknown RIRS path: {relative}")
    source = name.split("_", 1)[0]
    is_noise = "_noise_" in name.lower()
    return {
        "asset_type": "noise" if is_noise else "rir",
        "asset_subtype": "isotropic_noise" if is_noise else "real_rir",
        "source_corpus": {"air": "AIR", "RWCP": "RWCP", "RVB2014": "REVERB2014"}.get(source, source),
        "logical_group": source,
        "noise_class": "isotropic" if is_noise else "",
        "room_size": "",
        "room_id": "",
    }


def _relative_to_repo(path: Path, repo_root: Path) -> str:
    resolved = path.resolve(strict=True)
    raw_root = (repo_root / "data/raw_public").resolve(strict=True)
    try:
        resolved.relative_to(raw_root)
    except ValueError as exc:
        raise ValueError(f"source escapes data/raw_public: {path}") from exc
    return resolved.relative_to(repo_root.resolve(strict=True)).as_posix()


def _write_csv(path: Path, fieldnames: Sequence[str], rows: Iterable[Mapping[str, object]]) -> int:
    temp = path.with_suffix(path.suffix + ".tmp")
    count = 0
    with temp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="raise")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
            count += 1
    temp.replace(path)
    return count


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _wav_columns(info: WavInfo) -> Mapping[str, object]:
    return {
        "sample_rate": info.sample_rate or "",
        "channels": info.channels or "",
        "sample_width_bytes": info.sample_width_bytes or "",
        "frames": info.frames or "",
        "duration_seconds": info.duration_seconds if info.duration_seconds is not None else "",
        "header_valid": info.header_valid,
        "header_error": info.error,
    }


def _counter_json(counter: Counter[object]) -> Mapping[str, int]:
    return {str(key): counter[key] for key in sorted(counter, key=lambda value: str(value))}


def _build_himia(repo_root: Path, output_dir: Path) -> Mapping[str, object]:
    root = repo_root / "data/raw_public/hi_mia"
    manifest = output_dir / "himia_manifest.csv"
    fields = (
        "dataset", "official_split", "recommended_usage", "path", "speaker_id",
        "point_id", "mic_id", "speed", "utterance_id", "size_bytes", "sample_rate",
        "channels", "sample_width_bytes", "frames", "duration_seconds", "header_valid",
        "header_error",
    )
    summary: dict[str, object] = {"root": _relative_to_repo(root, repo_root)}
    split_rows: list[tuple[str, Path]] = []
    for split, audio_root in (("dev", root / "dev/SPEECHDATA/wav"), ("test", root / "test/wav")):
        split_rows.extend((split, path) for path in sorted(audio_root.rglob("*.wav")))
    sample_rates: Counter[object] = Counter()
    channels: Counter[object] = Counter()
    invalid = 0
    speaker_sets: dict[str, set[str]] = {"dev": set(), "test": set()}
    split_counts: Counter[str] = Counter()

    def rows() -> Iterable[Mapping[str, object]]:
        nonlocal invalid
        for split, path in split_rows:
            parsed = parse_himia_filename(path.name)
            if parsed is None:
                raise ValueError(f"unparseable HI-MIA filename: {path}")
            info = read_wav_info(path)
            sample_rates[info.sample_rate if info.sample_rate is not None else "invalid"] += 1
            channels[info.channels if info.channels is not None else "invalid"] += 1
            invalid += int(not info.header_valid)
            speaker_sets[split].add(parsed["speaker"])
            split_counts[split] += 1
            yield {
                "dataset": "HI-MIA",
                "official_split": split,
                "recommended_usage": "sv_train_or_calibration" if split == "dev" else "sv_independent_validation_only",
                "path": _relative_to_repo(path, repo_root),
                "speaker_id": parsed["speaker"],
                "point_id": parsed["point"],
                "mic_id": parsed["mic"],
                "speed": parsed["speed"],
                "utterance_id": parsed["utterance"],
                "size_bytes": path.stat().st_size,
                **_wav_columns(info),
            }

    row_count = _write_csv(manifest, fields, rows())
    dev_names = {path.name for split, path in split_rows if split == "dev"}
    test_names = {path.name for split, path in split_rows if split == "test"}
    scp_coverage = {}
    for key, path, available in (
        ("dev", root / "dev/SPEECHDATA/dev.scp", dev_names),
        ("test", root / "test/wav.scp", test_names),
    ):
        referenced = [Path(line.strip().split()[-1]).name for line in path.read_text().splitlines() if line.strip()]
        referenced_set = set(referenced)
        scp_coverage[key] = {
            "rows": len(referenced),
            "unique": len(referenced_set),
            "missing_audio": len(referenced_set - available),
            "unlisted_audio": len(available - referenced_set),
        }

    pattern_counts = Counter(
        re.sub(r"_(\d{2})_([SNF]\d{4}\.wav)$", r"_{}_\2", name) for name in test_names
    )
    pairs_manifest = output_dir / "himia_pairs.csv"
    pair_fields = (
        "protocol", "enroll_ref", "test_ref", "official_label", "same_speaker",
        "enroll_speaker_id", "test_speaker_id", "enroll_match_count", "test_match_count",
        "all_references_resolved",
    )
    pair_counts: dict[str, object] = {}

    def pair_rows() -> Iterable[Mapping[str, object]]:
        for protocol in ("trials_mic", "trials_1m"):
            labels: Counter[str] = Counter()
            missing = 0
            rows_seen = 0
            for line in (root / "test" / protocol).read_text().splitlines():
                if not line.strip():
                    continue
                enroll, test, label = line.split()
                enroll_parsed = parse_himia_filename(enroll.replace("{}", "01"))
                test_parsed = parse_himia_filename(test.replace("{}", "01"))
                if enroll_parsed is None or test_parsed is None:
                    raise ValueError(f"invalid trial row in {protocol}: {line}")
                enroll_matches = pattern_counts[enroll] if "{}" in enroll else int(enroll in test_names)
                test_matches = pattern_counts[test] if "{}" in test else int(test in test_names)
                resolved = bool(enroll_matches and test_matches)
                missing += int(not resolved)
                rows_seen += 1
                labels[label] += 1
                yield {
                    "protocol": protocol,
                    "enroll_ref": enroll,
                    "test_ref": test,
                    "official_label": label,
                    "same_speaker": enroll_parsed["speaker"] == test_parsed["speaker"],
                    "enroll_speaker_id": enroll_parsed["speaker"],
                    "test_speaker_id": test_parsed["speaker"],
                    "enroll_match_count": enroll_matches,
                    "test_match_count": test_matches,
                    "all_references_resolved": resolved,
                }
            pair_counts[protocol] = {
                "rows": rows_seen,
                "labels": _counter_json(labels),
                "unresolved_rows": missing,
            }

    pair_row_count = _write_csv(pairs_manifest, pair_fields, pair_rows())
    summary.update(
        {
            "audio_rows": row_count,
            "split_audio_rows": _counter_json(split_counts),
            "speakers": {split: len(values) for split, values in speaker_sets.items()},
            "speaker_overlap_dev_test": len(speaker_sets["dev"] & speaker_sets["test"]),
            "scp_coverage": scp_coverage,
            "test_v2_present": (root / "test_v2").is_dir(),
            "metadata_only_train_mapping_rows": sum(
                1 for line in (root / "filename_mapping/train_filename_mapping.txt").read_text().splitlines() if line.strip()
            ),
            "sample_rates": _counter_json(sample_rates),
            "channels": _counter_json(channels),
            "invalid_wav_headers": invalid,
            "official_pairs": pair_counts,
            "pair_rows": pair_row_count,
            "same_and_different_pairs_constructible": all(
                counts["labels"].get(label, 0) > 0
                for counts in pair_counts.values()
                for label in ("target", "nontarget")
            ),
        }
    )
    return summary


def _build_magicdata(repo_root: Path, output_dir: Path) -> Mapping[str, object]:
    root = repo_root / "data/raw_public/magicdata"
    with (root / "dev/TRANS.txt").open(encoding="utf-8-sig", newline="") as handle:
        transcript_rows = list(csv.DictReader(handle, delimiter="\t"))
    transcripts = {row["UtteranceID"]: row for row in transcript_rows}
    if len(transcripts) != len(transcript_rows):
        raise ValueError("MAGICDATA TRANS.txt contains duplicate utterance IDs")
    with (root / "metadata/SPKINFO.txt").open(encoding="utf-8-sig", newline="") as handle:
        speaker_rows = list(csv.DictReader(handle, delimiter="\t"))
    speakers = {row["SPKID"]: row for row in speaker_rows}
    assignments = assign_speaker_splits(row["SpeakerID"] for row in transcript_rows)
    wavs = sorted((root / "dev").glob("*/*.wav"))
    wav_names = {path.name for path in wavs}
    manifest = output_dir / "magicdata_manifest.csv"
    fields = (
        "dataset", "official_split", "experiment_split", "path", "utterance_id",
        "speaker_id", "transcript", "normalized_text", "semantic_char_count", "cjk_ratio",
        "short_zh_candidate", "command_like_candidate", "age", "gender", "dialect",
        "size_bytes", "sample_rate", "channels", "sample_width_bytes", "frames",
        "duration_seconds", "header_valid", "header_error",
    )
    lengths: Counter[int] = Counter()
    short_count = 0
    command_count = 0
    invalid = 0
    rates: Counter[object] = Counter()
    channel_counts: Counter[object] = Counter()
    split_audio: Counter[str] = Counter()
    path_speaker_mismatches = 0

    def rows() -> Iterable[Mapping[str, object]]:
        nonlocal short_count, command_count, invalid, path_speaker_mismatches
        for path in wavs:
            transcript = transcripts.get(path.name)
            if transcript is None:
                raise ValueError(f"MAGICDATA wav lacks transcript: {path}")
            speaker_id = transcript["SpeakerID"]
            path_speaker_mismatches += int(path.parent.name != speaker_id)
            features = magic_text_features(transcript["Transcription"])
            short_count += int(bool(features["short_zh_candidate"]))
            command_count += int(bool(features["command_like_candidate"]))
            lengths[int(features["semantic_char_count"])] += 1
            info = read_wav_info(path)
            invalid += int(not info.header_valid)
            rates[info.sample_rate if info.sample_rate is not None else "invalid"] += 1
            channel_counts[info.channels if info.channels is not None else "invalid"] += 1
            split = assignments[speaker_id]
            split_audio[split] += 1
            metadata = speakers.get(speaker_id, {})
            yield {
                "dataset": "MAGICDATA_Mandarin",
                "official_split": "dev",
                "experiment_split": split,
                "path": _relative_to_repo(path, repo_root),
                "utterance_id": path.name,
                "speaker_id": speaker_id,
                "transcript": transcript["Transcription"],
                **features,
                "age": metadata.get("Age", ""),
                "gender": metadata.get("Gender", ""),
                "dialect": metadata.get("Dialect", ""),
                "size_bytes": path.stat().st_size,
                **_wav_columns(info),
            }

    row_count = _write_csv(manifest, fields, rows())
    scp = {}
    for split in ("dev", "train", "test"):
        path = root / f"metadata/{split}.scp"
        refs = [line.split("\t", 1)[0] for line in path.read_text().splitlines() if line.strip()]
        ref_set = set(refs)
        scp[split] = {
            "rows": len(refs),
            "unique": len(ref_set),
            "audio_present_locally": len(ref_set & wav_names),
            "metadata_only": split != "dev" and not bool(ref_set & wav_names),
        }
    ordered_lengths = [length for length, count in sorted(lengths.items()) for _ in range(count)]
    percentile = lambda p: ordered_lengths[round((len(ordered_lengths) - 1) * p)]
    split_speakers = Counter(assignments.values())
    length_bins = Counter(
        "1-4"
        if length <= 4
        else "5-8"
        if length <= 8
        else "9-12"
        if length <= 12
        else "13-16"
        if length <= 16
        else "17-20"
        if length <= 20
        else "21-30"
        if length <= 30
        else ">30"
        for length in ordered_lengths
    )
    return {
        "root": _relative_to_repo(root, repo_root),
        "audio_rows": row_count,
        "transcript_rows": len(transcript_rows),
        "audio_without_transcript": len(wav_names - set(transcripts)),
        "transcript_without_audio": len(set(transcripts) - wav_names),
        "speakers_in_audio": len({row["SpeakerID"] for row in transcript_rows}),
        "spkinfo_rows": len(speaker_rows),
        "audio_speakers_missing_spkinfo": len({row["SpeakerID"] for row in transcript_rows} - set(speakers)),
        "path_speaker_mismatches": path_speaker_mismatches,
        "official_scp": scp,
        "experiment_split_policy": "speaker-disjoint exact 70/15/15 in sha256(public_audio_inventory_v1:speaker_id) order",
        "experiment_split_speakers": _counter_json(split_speakers),
        "experiment_split_audio": _counter_json(split_audio),
        "text_length": {
            "unit": "NFKC characters excluding whitespace/punctuation/separators",
            "min": min(ordered_lengths),
            "p10": percentile(0.10),
            "p25": percentile(0.25),
            "p50": percentile(0.50),
            "p75": percentile(0.75),
            "p90": percentile(0.90),
            "p95": percentile(0.95),
            "max": max(ordered_lengths),
            "mean": round(sum(ordered_lengths) / len(ordered_lengths), 6),
            "bins": _counter_json(length_bins),
        },
        "short_zh_definition": "2-20 semantic characters and CJK ratio >= 0.9",
        "short_zh_candidates": short_count,
        "command_like_definition": "short_zh_candidate and contains a fixed command/domain term",
        "command_like_terms": list(COMMAND_TERMS),
        "command_like_candidates": command_count,
        "sample_rates": _counter_json(rates),
        "channels": _counter_json(channel_counts),
        "invalid_wav_headers": invalid,
    }


def _background_noise_ids(path: Path) -> frozenset[str]:
    values = []
    in_background = False
    for line in path.read_text().splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.lower() == "background noises:":
            in_background = True
            continue
        if stripped.endswith(":"):
            in_background = False
            continue
        if in_background:
            values.append(stripped)
    return frozenset(values)


def _build_rirs(repo_root: Path, output_dir: Path) -> Mapping[str, object]:
    public_root = repo_root / "data/raw_public/rirs_noises"
    root = public_root / "RIRS_NOISES"
    background_ids = _background_noise_ids(root / "pointsource_noises/ANNOTATIONS")
    wavs = sorted(root.rglob("*.wav"))
    manifest = output_dir / "rirs_manifest.csv"
    fields = (
        "dataset", "path", "asset_type", "asset_subtype", "source_corpus", "logical_group",
        "noise_class", "room_size", "room_id", "recommended_usage", "direct_augmentation_ok",
        "size_bytes", "sample_rate", "channels", "sample_width_bytes", "frames",
        "duration_seconds", "header_valid", "header_error",
    )
    types: Counter[str] = Counter()
    subtypes: Counter[str] = Counter()
    sources: Counter[str] = Counter()
    rates: Counter[object] = Counter()
    channels: Counter[object] = Counter()
    widths: Counter[object] = Counter()
    invalid = 0
    direct_ok = 0
    duration_by_subtype: dict[str, list[float]] = {}

    def rows() -> Iterable[Mapping[str, object]]:
        nonlocal invalid, direct_ok
        for path in wavs:
            relative = path.relative_to(root)
            classification = classify_rirs_path(relative, background_ids)
            info = read_wav_info(path)
            format_ok = bool(
                info.header_valid
                and info.sample_rate == 16000
                and info.sample_width_bytes == 2
                and info.channels == 1
            )
            ok = bool(
                format_ok
                and (
                    classification["asset_type"] == "rir"
                    or (info.duration_seconds is not None and info.duration_seconds >= 1.0)
                )
            )
            invalid += int(not info.header_valid)
            direct_ok += int(ok)
            types[classification["asset_type"]] += 1
            subtypes[classification["asset_subtype"]] += 1
            sources[classification["source_corpus"]] += 1
            rates[info.sample_rate if info.sample_rate is not None else "invalid"] += 1
            channels[info.channels if info.channels is not None else "invalid"] += 1
            widths[info.sample_width_bytes if info.sample_width_bytes is not None else "invalid"] += 1
            if info.duration_seconds is not None:
                duration_by_subtype.setdefault(classification["asset_subtype"], []).append(info.duration_seconds)
            yield {
                "dataset": "RIRS_NOISES",
                "path": _relative_to_repo(path, repo_root),
                **classification,
                "recommended_usage": "train_augmentation_only",
                "direct_augmentation_ok": ok,
                "size_bytes": path.stat().st_size,
                **_wav_columns(info),
            }

    row_count = _write_csv(manifest, fields, rows())
    duration_summary = {}
    for subtype, durations in duration_by_subtype.items():
        durations.sort()
        duration_summary[subtype] = {
            "min": durations[0],
            "median": durations[len(durations) // 2],
            "max": durations[-1],
        }
    return {
        "root": _relative_to_repo(public_root, repo_root),
        "audio_rows": row_count,
        "asset_types": _counter_json(types),
        "asset_subtypes": _counter_json(subtypes),
        "source_corpora": _counter_json(sources),
        "background_point_noise_annotations": len(background_ids),
        "sample_rates": _counter_json(rates),
        "channels": _counter_json(channels),
        "sample_width_bytes": _counter_json(widths),
        "invalid_wav_headers": invalid,
        "direct_augmentation_ok": direct_ok,
        "direct_augmentation_rule": "valid mono 16 kHz 16-bit PCM WAV; noise duration >= 1 s; multichannel assets require explicit channel selection",
        "duration_seconds_by_subtype": duration_summary,
        "default_usage": "train augmentation only; logical_group is retained for a later group-disjoint held-out augmentation protocol",
    }


def build_public_data_inventory(repo_root: Path, output_dir: Path) -> Path:
    repo_root = Path(repo_root).resolve(strict=True)
    raw_root = (repo_root / "data/raw_public").resolve(strict=True)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    resolved_output = output_dir.resolve(strict=True)
    allowed_output = (repo_root / "data/manifests").resolve(strict=True)
    try:
        resolved_output.relative_to(allowed_output)
    except ValueError as exc:
        raise ValueError("output must be under data/manifests") from exc
    if "datasetA" in raw_root.as_posix():
        raise ValueError("public data root unexpectedly references datasetA")
    report = {
        "schema_version": SCHEMA_VERSION,
        "policy": {
            "raw_public_read_only": True,
            "competition_data_used": False,
            "competition_data_root": "dataset/datasetA (not inspected or modified by this builder)",
            "downloads_performed": False,
            "audio_content_hashing": False,
            "manifest_hash_note": "SHA-256 below seals generated indexes; source rows include path, size and WAV header metadata.",
        },
        "hi_mia": _build_himia(repo_root, output_dir),
        "magicdata": _build_magicdata(repo_root, output_dir),
        "rirs_noises": _build_rirs(repo_root, output_dir),
    }
    artifact_names = (
        "himia_manifest.csv",
        "himia_pairs.csv",
        "magicdata_manifest.csv",
        "rirs_manifest.csv",
    )
    report["artifacts"] = {
        name: {"sha256": _sha256(output_dir / name), "size_bytes": (output_dir / name).stat().st_size}
        for name in artifact_names
    }
    report_path = output_dir / "public_data_inventory.json"
    temp = report_path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temp.replace(report_path)
    return report_path
