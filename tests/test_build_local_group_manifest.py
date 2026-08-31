"""Tests for the local wake-component substitute manifest builder."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.build_local_group_manifest import build_group_manifest_rows


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


class BuildGroupManifestRowsTest(unittest.TestCase):
    def test_groups_positives_by_text_and_negatives_singleton(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_jsonl(
                root / "pos.jsonl",
                [
                    {"id": 0, "唤醒文本": "你好科慕", "识别文本": " 空调打开 "},
                    {"id": 1, "唤醒文本": "hi colmo", "识别文本": "空调打开"},
                    {"id": 2, "唤醒文本": "hi colmo", "识别文本": "灯光亮度调到百分之三十"},
                ],
            )
            _write_jsonl(
                root / "neg.jsonl",
                [
                    {"id": 1000, "唤醒文本": "hi colmo", "识别文本": None},
                    {"id": 1001, "唤醒文本": "你好科慕", "识别文本": None},
                ],
            )
            rows = build_group_manifest_rows(root)

        components = {row["id"]: row["wake_component"] for row in rows}
        self.assertEqual(components["0"], components["1"])
        self.assertNotEqual(components["0"], components["2"])
        self.assertNotEqual(components["1000"], components["1001"])
        labels = {row["id"]: row["label"] for row in rows}
        self.assertEqual(labels["0"], " 空调打开 ")
        self.assertIsNone(labels["1000"])

    def test_rejects_duplicate_ids_and_bad_labels(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_jsonl(root / "pos.jsonl", [{"id": 0, "识别文本": "空调打开"}])
            _write_jsonl(root / "neg.jsonl", [{"id": 0, "识别文本": None}])
            with self.assertRaises(ValueError):
                build_group_manifest_rows(root)

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_jsonl(root / "pos.jsonl", [{"id": 5, "识别文本": "   "}])
            with self.assertRaises(ValueError):
                build_group_manifest_rows(root)

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_jsonl(root / "pos.jsonl", [])
            _write_jsonl(root / "neg.jsonl", [{"id": 9, "识别文本": "not null"}])
            with self.assertRaises(ValueError):
                build_group_manifest_rows(root)


if __name__ == "__main__":
    unittest.main()
