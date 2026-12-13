"""Generate a fixed quota of unique video comments per card from a BV list."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import re
from threading import Lock
from urllib.error import HTTPError

import collect_video as v

CARDS = ("passersby", "share", "whale")
RICH_CARDS = ("anchovy", "tide", "rewind")
SEGMENTS = 6
SLOTS = 8


def pictures(source):
    movie, title, duration = v.probe(source)
    stamps = v.frame_times(duration, SEGMENTS * SLOTS, 42, source, "pool", 0)
    content, used = v.context(movie, title, "", stamps)
    pools = [[] for _ in range(SEGMENTS)]
    for stamp, image in zip(used, content[1:]):
        pools[int(stamp * SEGMENTS / duration)].append((stamp, image))
    if not all(pools):
        raise ValueError("部分时间段没有画面")
    return title, content[0], pools


def mentions(text):
    return bool(re.search(r"wenxig|主人|[@＠]", text, re.I))


def request(source, frames, persona, sample, mention, instruction=""):
    title, header, pools = frames
    rng = random.Random(v.encode([source, persona, sample]))
    stamps, images = zip(*(rng.choice(pool) for pool in pools))
    if mention is not None:
        direction = ("这一次自然地提到主人，称呼主人或直接 @wenxig。" if mention else
                     "这一次直接说想分享的内容，省掉称呼，不出现主人、昵称、用户名或任何 @ 提及。")
        header = dict(header, text=direction + "\n" + header["text"])
    result = v.generate([header, *images], persona, sample, instruction)
    return dict(**result, title=title, frame_seconds=stamps, video=source)


def normalized(text):
    return re.sub(r'[\W_]+', '', text).casefold()


def quotas(count, cards=CARDS):
    short, share, whale = cards
    return [(short, None, count), (share, True, count // 2),
            (share, False, count - count // 2), (whale, None, count)]


def matches(row, card, mention):
    return row["source"] == card and (mention is None or mentions(row["text"]) == mention)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--jobs", type=int, default=12)
    parser.add_argument("--cached-only", action="store_true")
    parser.add_argument("--rich", action="store_true", help="改用小银鱼、小满、阿洄三张视频卡")
    args = parser.parse_args()
    cards = RICH_CARDS if args.rich else CARDS
    prompts = v.RICH if args.rich else v.CARDS
    ids = args.manifest.read_text().split()
    if not ids or not all(re.fullmatch(r'BV[0-9a-zA-Z]{10}', x) for x in ids):
        parser.error("需要每行一个 BV 号")
    if len(set(ids)) != len(ids) or min(args.count, args.jobs) < 1:
        parser.error("检查重复 BV 号及配额")
    v.load_key()
    version = v.digest(v.encode([ids, [prompts[c].read_text() for c in cards], v.TASK, v.MODEL]))
    state = v.CACHE / "quota" / version
    seen = set()
    lock = Lock()
    records = {}
    for bv in ids:
        path = state / (bv + ".json")
        previous = json.loads(path.read_text()) if path.exists() else []
        records[bv] = [row for card, mention, target in quotas(args.count, cards)
                       for row in [r for r in previous if matches(r, card, mention)][:target]]
        seen.update(normalized(r["text"]) for r in records[bv])

    def collect(bv):
        rows = records[bv]
        source = v.identify(bv, Path.cwd())[1]
        if len(rows) >= args.count * len(cards):
            return
        if args.cached_only and not (v.CACHE / "media" / v.digest(source) / "title.txt").exists():
            return
        try:
            frames = pictures(source)
            for card, mention, target in quotas(args.count, cards):
                missing = target - sum(matches(r, card, mention) for r in rows)
                index = max((r["sample"] for r in rows if r["source"] == card), default=-1) + 1
                limit = index + missing + 25
                while missing > 0 and index < limit:
                    batch = range(index, min(index + missing, limit))
                    futures = [api.submit(request, source, frames, card, i, mention) for i in batch]
                    index += len(futures)
                    for future in futures:
                        result = future.result()
                        text = result["text"]
                        if not matches(result, card, mention):
                            continue
                        key = normalized(text)
                        with lock:
                            if not key or key == "潜水" or key in seen:
                                continue
                            seen.add(key)
                        rows.append(dict(**result, question=bv, content=text))
                        v.save(state / (bv + ".json"), v.encode(rows))
                        missing -= 1
                print(bv, card, mention, target - missing, "total", sum(map(len, records.values())), flush=True)
        except HTTPError as exc:
            print(bv, "HTTP", exc.code, flush=True)
            if exc.code in (401, 402, 403):
                raise
        except Exception as exc:
            print(bv, str(exc)[-350:], flush=True)

    with ThreadPoolExecutor(args.jobs) as api, ThreadPoolExecutor(4) as pool:
        list(pool.map(collect, ids))
    for card in cards:
        rows = [dict(r, mentions_owner=mentions(r["text"])) for bv in ids
                for r in records[bv] if r["source"] == card]
        if rows:
            v.save(args.out / (card + ".json"), json.dumps(rows, ensure_ascii=False, indent=2))
    short = [bv for bv in ids if len(records[bv]) != args.count * len(cards)]
    print("incomplete", short)
    return int(bool(short))


if __name__ == "__main__":
    raise SystemExit(main())
