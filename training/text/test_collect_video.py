import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import collect_video as video


class BatchTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.manifest = self.root / "list.jsonl"
        self.start_patch(patch.object(video, "CACHE", self.root / "cache"))
        self.start_patch(patch.object(video, "ROOT", self.root))
        self.start_patch(patch.dict(video.os.environ, DEEPSEEK_API_KEY=""))
        (self.root / ".env").write_text("DEEPSEEK_API_KEY=test-only\n")
        self.start_patch(patch.object(video, "probe", side_effect=lambda src: (src, "title", 60)))
        self.context = self.start_patch(patch.object(
            video, "context", side_effect=lambda src, title, note, times: (str(src), times)))
        self.api = self.start_patch(patch.object(video, "complete"))

    def start_patch(self, mock):
        self.addCleanup(mock.stop)
        return mock.start()

    def batch(self, entries, *args):
        self.manifest.write_text("\n".join(map(json.dumps, entries)))
        with patch("sys.argv", ["collect", str(self.manifest), "--out", str(self.root), *args]):
            return video.main()

    def rows(self):
        return list(map(json.loads, (self.root / "samples.jsonl").read_text().splitlines()))

    @staticmethod
    def reply(text, finish="stop"):
        return dict(model="mock", id="id", choices=[dict(finish_reason=finish, message=dict(content=text))])

    def test_sampling(self):
        self.context.side_effect = lambda src, title, note, times: (str(times), times)
        self.api.side_effect = lambda payload: self.reply(payload["messages"][1]["content"])
        args = ([dict(video="clip.mp4")], "--persona", "all", "--samples", "2")
        self.assertEqual(self.batch(*args), 0)
        rows = self.rows()
        self.assertEqual(len(rows), 6)
        for row in rows:
            self.assertEqual(row["frame_seed"], 42)
            self.assertEqual([int(t // 10) for t in row["frame_seconds"]], list(range(6)))
        self.assertEqual(self.batch(*args, "--seed", "42"), 0)
        self.assertEqual(self.rows(), rows)
        self.assertEqual(self.api.call_count, 6)
        self.assertEqual(self.batch(*args, "--seed", "43"), 0)
        self.assertEqual(self.api.call_count, 12)
        self.context.reset_mock()
        self.assertEqual(self.batch(*args, "--uniform"), 0)
        self.assertEqual(self.context.call_count, 1)
        self.assertEqual(self.rows()[0]["frame_seconds"], [5, 15, 25, 35, 45, 55])

    def test_prepare(self):
        self.assertEqual(self.batch([dict(video="clip.mp4")], "--prepare", "--samples", "2"), 0)
        self.assertEqual(self.context.call_count, 2)
        self.api.assert_not_called()

    def test_video_prompts(self):
        self.api.return_value = self.reply("细节")
        entries = [dict(video="clip.mp4")]
        self.assertEqual(self.batch(entries), 0)
        self.assertEqual(self.rows()[0]["source"], "whale")
        self.assertEqual(self.batch(entries, "--persona", "all"), 0)
        prompts = [c.args[0]["messages"][0]["content"] for c in self.api.call_args_list]
        self.assertEqual(set(video.CARDS), {"whale", "share", "passersby"})
        self.assertEqual(set(prompts), {p.read_text() + video.TASK for p in video.CARDS.values()})
        self.assertTrue(all("顶层评论" in p and "群聊" not in p for p in prompts))

    def test_rich_prompts(self):
        self.api.return_value = self.reply("细节")
        self.assertEqual(self.batch([dict(video="clip.mp4")], "--persona", "rich", "--persona", "tide"), 0)
        prompts = [c.args[0]["messages"][0]["content"] for c in self.api.call_args_list]
        self.assertEqual(set(video.RICH), {"anchovy", "tide", "rewind"})
        self.assertCountEqual(prompts, [p.read_text() + video.TASK for p in video.RICH.values()])

    def test_batch(self):
        self.api.side_effect = lambda payload: self.reply(payload["messages"][1]["content"])
        entries = [dict(video="BV161nZ6JE6b", controls=["真人"]),
                   dict(video="https://www.bilibili.com/video/BV161nZ6JE6b/?p=1"),
                   dict(video="BV161nZ6JE6b?p=2")]
        self.assertEqual(self.batch(entries, "--persona", "all", "--samples", "2"), 0)
        self.assertEqual(video.os.environ["DEEPSEEK_API_KEY"], "test-only")
        self.assertEqual(self.api.call_count, 4 * len(video.CARDS))
        self.assertEqual([r["label"] for r in self.rows()], [1, 0, 1])
        self.assertEqual({r["question"] for r in self.rows()}, {"BV161nZ6JE6b"})

    def test_resume(self):
        self.api.side_effect = [self.reply("截断", "length"), self.reply("好"), self.reply("补上")]
        entries = [dict(video="clip.mp4")]
        self.assertEqual(self.batch(entries, "--samples", "2"), 1)
        self.assertEqual(self.rows()[0]["text"], "好")
        self.assertEqual(self.batch(entries, "--samples", "2"), 0)
        self.assertEqual(self.api.call_count, 3)
        self.assertEqual([r["text"] for r in self.rows()], ["补上", "好"])

    def test_invalid_and_conflict(self):
        self.api.side_effect = [self.reply("重复"), self.reply("[潜水]")]
        self.assertEqual(self.batch([dict(video="bad"), dict(video="clip.mp4", controls=["重复"])],
                                    "--samples", "2"), 1)
        self.assertEqual(self.rows(), [])
        self.assertEqual(len((self.root / "errors.jsonl").read_text().splitlines()), 2)
