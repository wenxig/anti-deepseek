"""Pair authentic DeepSeek completions with HC3-Chinese open_qa answers."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import re
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

MODEL = "deepseek-flash"
ENDPOINT = "https://api.deepseek.com/chat/completions"


def sample(path, count):
    eligible = []
    seen = set()
    topics = re.compile("游戏|电影|学习|读书|数学|英语|音乐|钢琴|历史|旅游|文学|动漫|小说|相机|摄影|美食|咖啡|运动|足球|绘画|大学|漫画|篮球|烹饪")
    for line in path.read_text().splitlines():
        row = json.loads(line)
        q = row["question"].strip()
        if q in seen or not topics.search(q) or len(q) > 250:
            continue
        answers = [next((s.strip() for s in row[k] if len(s.strip()) >= 24), "")
                   for k in ("human_answers", "chatgpt_answers")]
        if all(answers):
            seen.add(q)
            eligible.append((q, *answers))
    random.Random(42).shuffle(eligible)
    return eligible[:count]


def complete(payload):
    req = Request(ENDPOINT, json.dumps(payload).encode(), headers={
        "Content-Type": "application/json",
        "Authorization": "Bearer " + os.environ["DEEPSEEK_API_KEY"]})
    for attempt in range(3):
        try:
            with urlopen(req, timeout=90) as r:
                return json.load(r)
        except (HTTPError, URLError, TimeoutError) as exc:
            if isinstance(exc, HTTPError) and exc.code < 500 and exc.code != 429:
                raise
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def fetch(question, cache):
    key = hashlib.sha256(question.encode()).hexdigest()
    target = cache / (key + ".json")
    if target.exists():
        return json.loads(target.read_text())
    payload = dict(model=MODEL, messages=[dict(role="user", content=question)],
                   max_tokens=768, thinking={"type": "disabled"})
    response = complete(payload)
    choice = response["choices"][0]
    answer = dict(text=choice["message"]["content"], model=response["model"],
                  finish=choice["finish_reason"], usage=response.get("usage"),
                  collected=datetime.now(timezone.utc).isoformat())
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(answer, ensure_ascii=False))
    tmp.replace(target)
    return answer


def alpaca_sample(path, count):
    eligible = []
    seen = set()
    topics = re.compile("阅读|书籍|电影|学习|音乐|文学|小说|烹饪|旅行|运动|绘画|摄影|天气|学校|城市|故事|公园|自然|诗歌|植物|动物|地球")
    for row in json.loads(path.read_text()):
        q = row["instruction"].strip()
        if (row["input"].strip() or not topics.search(q) or q in seen
                or len(q) > 200 or len(row["output"].strip()) < 24):
            continue
        seen.add(q)
        eligible.append((q, row["output"].strip()))
    random.Random(42).shuffle(eligible)
    return eligible[:count]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("--corpus", choices=["hc3", "alpaca"], default="hc3")
    p.add_argument("output", type=Path)
    p.add_argument("--count", type=int, default=160)
    args = p.parse_args()
    if args.count < 1:
        p.error("--count must be positive")
    cache = Path("build/deepseek-flash-v1")
    cache.mkdir(parents=True, exist_ok=True)
    sampler = sample if args.corpus == "hc3" else alpaca_sample
    sources = ["HC3-human", "HC3-chatgpt"] if args.corpus == "hc3" else ["Alpaca-GPT4-zh"]
    rows = sampler(args.input, args.count)
    print(f"Collecting {len(rows)} matched prompts", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".partial")
    with tmp.open("w") as stream, ThreadPoolExecutor(6) as pool:
        for (q, *negatives), answer in zip(rows, pool.map(lambda row: fetch(row[0], cache), rows)):
            if not answer["text"] or answer["finish"] not in ("stop", "length"):
                continue
            for source, text in zip([*sources, MODEL], [*negatives, answer["text"]]):
                record = dict(question=q, text=text, source=source, label=int(source == MODEL))
                if source == MODEL:
                    record.update({k: v for k, v in answer.items() if k != "text"})
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    tmp.replace(args.output)


if __name__ == "__main__":
    main()
