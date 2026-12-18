"""One additional balanced batch over the original video corpus."""
from concurrent.futures import ThreadPoolExecutor
import json
import re
from threading import Lock
import unicodedata

import collect_quota as q
import collect_video as v

ROOT = v.ROOT / "datasets/text/collection/deepseek"
OUT = ROOT / "increment-01"
MODES = {
    "original": "",
    "rich": "",
    "guided": "先抓住一个让你印象深刻的具体事实，再用一句很短的个人判断收尾。把最想评价的东西单独拎出来，把态度放在最后。可以欣赏、佩服、认同、质疑或调侃。说完就停。",
    "fewshot": """学习下面评论的节奏和说话习惯，按当前视频自由发挥，不能复用示例里的具体内容。
半夜三点还在调参数，这毅力我服
前面埋了八集的伏笔终于收回来了，这编剧我认
连路人的表情都做了，这工作量我信了
刚说完不会翻车下一秒就掉下去了，这节目效果""",
    "targeted": "前半句描述视频里的具体事实，后半句用短语点出评价对象，最后用第一人称作出判断。末尾两个字用「{}」，不要加语气词或解释。",
}
ENDINGS = ("我服", "我认", "我信")
# Swap the targeted slots for ordinary reactions on sensitive real-world topics.
SWAPS = {"BV1pTyAz3EHY": "BV1J8CtzBE6k", "BV1NeCfzTEtN": "BV1zmC4zTEDy",
         "BV1X8yNzAEhP": "BV1AECxzTEbv", "BV1g6CWzLEQ3": "BV1C2yAzCEdf"}


def plan(bv, index):
    for family, (old, rich) in enumerate(zip(q.CARDS, q.RICH_CARDS)):
        for card, base, n in [(old, "original", 8), (rich, "rich", 6)]:
            targeted = int((index + family) % 2 == (card == rich))
            if bv in SWAPS:
                targeted = 0
            elif bv in SWAPS.values():
                targeted = 1
            modes = [base] * n + ["fewshot"] + ["guided"] * (9 - n - targeted) + ["targeted"] * targeted
            for slot, mode in enumerate(modes):
                mention = bool((index + slot) % 2) if family == 1 else None
                ending = ENDINGS[(index + family + (card == rich and bv in SWAPS.values())) % 3] if mode == "targeted" else ""
                yield card, slot, mode, mention, ending


def key(text):
    return q.normalized(re.sub(r"[@＠]?wenxig", "", unicodedata.normalize("NFKC", text), flags=re.I))


def matches_ending(text, ending):
    if not ending:
        return True
    # Require a nonempty evaluation phrase before the stance, not a bare “，我服”.
    return bool(re.search(r"[，,。！？!?\s][^，,。！？!?\s]+" + ending + r"[\W_]*$", text))


def main():
    v.load_key()
    original = [row for c in q.CARDS for row in json.loads((ROOT / (c + ".json")).read_text())]
    videos = {r["bvid"]: {k: r[k] for k in ("bvid", "question", "video_title", "footage", "footage_seconds")}
              for r in original}
    assert len(videos) == 40 and len(original) == 2400 and set(SWAPS).union(SWAPS.values()) <= videos.keys()
    seen = {key(r["text"]) for r in original}
    for path in (ROOT.parent / "human").glob("*.json"):
        seen.update(key(r["content"]) for r in json.loads(path.read_text()))
    seen.update(key(s) for s in MODES["fewshot"].splitlines())
    version = v.digest(v.encode([MODES, v.TASK, v.MODEL, list(videos), SWAPS,
                                 [p.read_text() for p in (v.CARDS | v.RICH).values()]]))
    state = v.CACHE / "increment" / version
    records = {}
    for bv in videos:
        path = state / (bv + ".json")
        rows = json.loads(path.read_text()) if path.exists() else []
        records[bv] = rows
        seen.update(key(r["text"]) for r in rows)
    lock = Lock()

    def process(item):
        index, bv = item
        rows = records[bv]
        if len(rows) == 60:
            return
        src = v.identify(bv, v.ROOT)[1]
        frames = q.pictures(src)
        done = {(r["source"], r["slot"]) for r in rows}
        pending = [job for job in plan(bv, index) if job[:2] not in done]
        cursor = state / "attempts" / (bv + ".txt")
        start = int(cursor.read_text()) if cursor.exists() else 0
        for attempt in range(start, start + 12):
            if not pending:
                break
            futures = []
            for card, slot, mode, mention, ending in pending:
                sample = 10000 + slot + attempt * 10
                futures.append(api.submit(q.request, src, frames, card, sample, mention, MODES[mode].format(ending)))
            retry = []
            for job, future in zip(pending, futures):
                card, slot, mode, mention, ending = job
                try:
                    result = future.result()
                except Exception as exc:
                    if getattr(exc, "code", 0) in (401, 402, 403):
                        raise
                    print(bv, card, str(exc)[:120], flush=True)
                    retry.append(job)
                    continue
                text = result["text"]
                k = key(text)
                with lock:
                    if (not k or k in seen or "潜水" in text or not q.matches(result, card, mention)
                            or not matches_ending(text, ending)):
                        retry.append(job)
                        continue
                    seen.add(k)
                rows.append(dict(**videos[bv], **result, content=text, mode=mode, slot=slot,
                                 target_ending=ending, mentions_owner=q.mentions(text)))
                v.save(state / (bv + ".json"), v.encode(rows))
            pending = retry
        if pending:
            v.save(cursor, str(start + 12))
        print(bv, len(rows), "total", sum(map(len, records.values())), flush=True)

    with ThreadPoolExecutor(20) as api, ThreadPoolExecutor(5) as pool:
        list(pool.map(process, enumerate(videos)))
    rows = [r for group in records.values() for r in group]
    if len(rows) != 2400:
        raise ValueError(f"Only {len(rows)} accepted, check cached progress")
    for mode in MODES:
        batch = [r for r in rows if r["mode"] == mode]
        v.save(OUT / (mode + ".json"), json.dumps(batch, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
