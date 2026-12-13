import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import collect_quota as quota


class QuotaTest(unittest.TestCase):
    def test_fill_resume_and_mix(self):
        for rich in (False, True):
            with self.subTest(rich=rich):
                self.check_batch(rich)

    def check_batch(self, rich):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "list.txt"
            ids = ["BV1pTyAz3EHY", "BV1AECxzTEbv"]
            manifest.write_text("\n".join(ids))
            args = ["quota", str(manifest), "--out", str(root), "--count", "4"]

            if rich:
                args.append("--rich")

            def generate(source, frames, persona, sample, mention):
                prefix = "@wenxig " if mention else ""
                text = prefix + source + persona + str(sample)
                if sample == 0:
                    text = "[潜水]"
                if sample == 2:
                    text = prefix + source + persona + "1！"
                return dict(text=text, source=persona, sample=sample)

            with patch.object(quota.v, "CACHE", root), patch.object(quota.v, "load_key"), \
                    patch.object(quota, "pictures"), patch("sys.argv", args), \
                    patch.object(quota, "request", side_effect=generate) as api:
                self.assertEqual(quota.main(), 0)
                api.reset_mock()
                self.assertEqual(quota.main(), 0)
                api.assert_not_called()
            for card in (quota.RICH_CARDS if rich else quota.CARDS):
                rows = json.loads((root / (card + ".json")).read_text())
                self.assertEqual(len({quota.normalized(r["text"]) for r in rows}), 8)
                for bv in ids:
                    group = [r for r in rows if r["question"] == bv]
                    self.assertEqual(len(group), 4)
                    self.assertEqual(sum(r["mentions_owner"] for r in group), 2 if card in ("share", "tide") else 0)
