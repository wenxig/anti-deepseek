from collections import Counter
import json
from pathlib import Path
import tempfile
import unittest

from prepare_comments import prepare


class ExtendTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)

    def read(self, name):
        return [json.loads(line) for line in (self.out / (name + ".jsonl")).read_text().splitlines()]

    def test_clean_before_deduplication(self):
        rows = [("BV0000000000", "真人", 0, text, None)
                for text in ("回复 @甲 :正文", "回复 @乙： 正文", "回复 @丙 :", "普通回复 @丁 :保留")]
        prepare(rows, self.out)
        self.assertEqual([r["text"] for r in self.read("train")], ["正文", "普通回复 @丁 :保留"])

    def test_preserve_old_videos_and_texts(self):
        previous = {"BV0000000000": "test", "BV0000000001": "train", "BV0000000002": "valid"}
        rows = [(f"BV{i:010}", "新增", 0, f"评论{i}", None) for i in range(3, 13)]
        rows += [
            ("BV0000000003", "新增", 0, "Ａ B C", None),
            ("BV0000000000", "原有", 0, "abc", None),
            ("BV0000000000", "原有", 0, "冲突", None),
            ("BV0000000001", "whale", 1, "冲 突", "guided"),
            ("BV0000000001", "whale", 1, "训练", "original"),
            ("BV0000000002", "tide", 1, "验证", "rich"),
        ]
        prepare(rows, self.out, previous)
        mapping = json.loads((self.out / "videos.json").read_text())
        self.assertTrue(previous.items() <= mapping.items())
        self.assertEqual(Counter(mapping.values()), dict(train=7, valid=3, test=3))
        self.assertIn("abc", [r["text"] for r in self.read("human-test")])
        combined = [r for s in ("train", "valid", "test") for r in self.read(s)]
        self.assertEqual(len(combined), 13)
        self.assertFalse(any("冲" in r["text"] for r in combined))

    def test_only_held_out_targets_are_evaluated(self):
        previous = {"BV0000000000": "test", "BV0000000001": "train", "BV0000000002": "valid"}
        rows = [(bv, "whale", 1, split, "targeted") for bv, split in previous.items()]
        prepare(rows, self.out, previous)
        for split in previous.values():
            self.assertEqual(self.read(split), [])
        self.assertEqual([r["text"] for r in self.read("targeted-test")], ["test"])
        with self.assertRaisesRegex(ValueError, "原始视频缺失"):
            prepare(rows[1:], self.out, previous)
        with self.assertRaisesRegex(ValueError, "已有视频分区"):
            prepare(rows, self.out, {**previous, "BV0000000000": "train"})
