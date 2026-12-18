"""Build disjoint Bilibili video splits from the local comment snapshots."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import unicodedata

from comment_text import strip_reply_prefix

ROOT = Path(__file__).resolve().parents[2] / "datasets/text/collection"
OUT = ROOT / "text-splits"


def read_rows(with_increment=False):
    with (ROOT / "human/核对表.tsv").open(encoding="utf-8-sig") as file:
        audit = list(csv.DictReader(file, delimiter="\t"))
    for area in sorted({r["分区"] for r in audit}):
        rows = json.loads((ROOT / "human" / (area + ".json")).read_text())
        offset = 0
        for record in audit:
            if record["分区"] != area:
                continue
            count = sum(int(record[k] or 0) for k in ("主评论数", "子评论数"))
            for row in rows[offset:offset + count]:
                yield record["BV号"], area, 0, row["content"], None
            offset += count
        if offset != len(rows):
            raise ValueError(f"{area} 核对表行数与评论不一致")
    for card in ("passersby", "share", "whale"):
        for r in json.loads((ROOT / "deepseek" / (card + ".json")).read_text()):
            if r["label"] != 1 or r["source"] != card or r["bvid"] != r["question"]:
                raise ValueError("生成样本的标签、来源或 BV 不一致")
            yield r["bvid"], card, 1, r["content"], None

    if with_increment:
        folder = ROOT / "deepseek/increment-01"
        for mode, expected in (("original", 960), ("rich", 720), ("guided", 360),
                               ("fewshot", 240), ("targeted", 120)):
            rows = json.loads((folder / (mode + ".json")).read_text())
            if len(rows) != expected:
                raise ValueError(f"{mode} 配额不完整")
            for r in rows:
                if r["label"] != 1 or r["mode"] != mode or r["bvid"] != r["question"]:
                    raise ValueError("增量样本的标签、模式或 BV 不一致")
                yield r["bvid"], r["source"], 1, r["content"], mode


def save(name, rows):
    name.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def prepare(rows, out, previous=None):
    # Keep historical texts assigned to their original video even when an
    # earlier-sorting new category contains the same comment.
    if previous is not None:
        rows = sorted(rows, key=lambda row: row[0] not in previous)
    by_text, conflicts, groups = {}, set(), {}
    raw = [0, 0]
    for bv, source, label, content, mode in rows:
        raw[label] += 1
        if not re.fullmatch(r"BV[0-9A-Za-z]{10}", bv):
            raise ValueError(bv)
        content = strip_reply_prefix(content)
        text = re.sub(r"[@＠]?wenxig\b", "", content, flags=re.I | re.ASCII).strip()
        key = "".join(unicodedata.normalize("NFKC", text).casefold().split())
        if not key:
            continue
        sample = dict(question=bv, text=text, label=label, source=source)
        if previous is not None and mode:
            sample["mode"] = mode
        row = by_text.setdefault(key, sample)
        if row["label"] != label:
            conflicts.add(key)
        group = "deepseek" if label else source
        if groups.setdefault(bv, group) != group:
            raise ValueError("视频跨来源重复 " + bv)
    mapping = {} if previous is None else previous.copy()
    if mapping.keys() - groups.keys():
        raise ValueError("原始视频缺失")
    for group in sorted(set(groups.values())):
        videos = sorted((bv for bv in groups if groups[bv] == group and bv not in mapping),
                        key=lambda bv: hashlib.sha256(("20261213/" + bv).encode()).digest())
        n = len(videos) // 5
        for i, bv in enumerate(videos):
            mapping[bv] = "test" if i < n else "valid" if i < 2*n else "train"
    if out == OUT / "increment-01" and json.loads((OUT / "videos.json").read_text()) != mapping:
        raise ValueError("增量数据改变了原始视频分区")
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "videos.json"
    if manifest.exists() and json.loads(manifest.read_text()) != mapping:
        raise ValueError("已有视频分区与当前数据不同，请保留旧测试集后另建分区")
    manifest.write_text(json.dumps(mapping, indent=2) + "\n")
    print("raw", raw, "conflicts", len(conflicts))
    for split in ("train", "valid", "test"):
        rows = [r for key, r in by_text.items() if key not in conflicts and mapping[r["question"]] == split]
        if previous is not None:
            if split == "test":
                save(out / "targeted-test.jsonl", [r for r in rows if r.get("mode") == "targeted"])
            rows = [r for r in rows if r.get("mode") != "targeted"]
        save(out / (split + ".jsonl"), rows)
        human = [r for r in rows if r["label"] == 0]
        if split == "test":
            save(out / "human-test.jsonl", human)
        print(split, "human", len(human), "generated", len(rows)-len(human),
              "videos", len({r["question"] for r in rows}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--with-increment", action="store_true", help="合并第一批增量，另存分区")
    mode.add_argument("--extend", action="store_true", help="保留原分区，加入新增真人视频和第一批增量")
    args = parser.parse_args()
    if args.extend:
        prepare(read_rows(True), OUT / "expanded", json.loads((OUT / "videos.json").read_text()))
    else:
        prepare(read_rows(args.with_increment), OUT / "increment-01" if args.with_increment else OUT)


if __name__ == "__main__":
    main()
