"""Exercise the actual QQ role prompt locally with simulated messaging tools."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

from collect import complete, MODEL

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "datasets/text"


def tool(name, description, fields, required=()):
    return {"type": "function", "function": {"name": name, "description": description,
            "parameters": {"type": "object", "properties": fields, "required": list(required)}}}


STRING = {"type": "string"}
TOOLS = [
    tool("send_message", "向群聊发送文字，每个数组元素是一条可见消息",
         {"messages": {"type": "array", "items": STRING}, "replyToMessageId": STRING},
         ["messages"]),
    tool("send_poke", "拍一拍群友", {"targetUserId": STRING}, ["targetUserId"]),
    tool("send_sticker", "发送收藏表情", {"stickerId": STRING}, ["stickerId"]),
    tool("list_stickers", "查看可用的收藏表情", {}),
]


def collect(scene, prompt, cache):
    messages = [{"role": "system", "content": prompt}, {"role": "user", "content": scene}]
    payload = dict(model=MODEL, messages=messages, tools=TOOLS, max_tokens=192,
                   thinking={"type": "disabled"})
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    path = cache / (digest + ".json")
    if path.exists():
        return json.loads(path.read_text())
    bubbles, events, response_ids = [], [], []
    for _ in range(3):
        response = complete(payload)
        response_ids.append(response["id"])
        choice = response["choices"][0]
        msg = choice["message"]
        calls = msg.get("tool_calls") or []
        if choice["finish_reason"] == "length":
            raise ValueError("Incomplete persona reply for " + scene)
        if msg.get("content", "") and not calls:
            bubbles.extend(line.strip() for line in msg["content"].splitlines() if line.strip())
        if not calls:
            break
        messages.append(msg)
        for call in calls:
            f = call["function"]
            args = json.loads(f["arguments"])
            name = f["name"]
            events.append(name)
            if name == "send_message":
                texts = args["messages"]
                if not isinstance(texts, list) or not all(isinstance(s, str) for s in texts):
                    raise ValueError("Invalid message array")
                bubbles.extend(s.strip() for s in texts if s.strip())
            messages.append({"role": "tool", "tool_call_id": call["id"],
                             "content": "[]" if name == "list_stickers" else "ok"})
        if "list_stickers" not in [c["function"]["name"] for c in calls]:
            break
    row = dict(model=response["model"], request_ids=response_ids, bubbles=bubbles,
               tools=events, prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest())
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(row, ensure_ascii=False))
    tmp.replace(path)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--persona", choices=["xiaojingyu", "deepsleep", "proplus", "roast", "sunba"], default="xiaojingyu")
    parser.add_argument("--audit", action="store_true", help="use fresh held-out conversations")
    parser.add_argument("--expand", action="store_true", help="sample additional training conversations")
    args = parser.parse_args()
    if args.audit and args.expand:
        parser.error("select only one corpus")
    persona = args.persona
    folder = DATASET / "persona" / persona
    prompt = (DATASET / "persona/archive/2026-12-13" / persona / "prompt.txt").read_text()
    with (DATASET / "persona/scenarios.tsv").open() as stream:
        cases = list(csv.DictReader(stream, delimiter="\t"))
    if persona == "deepsleep":
        cases = [case for case in cases if case["source"] == "LCCC-base"]
        with (folder / "game.tsv").open() as stream:
            cases.extend(csv.DictReader(stream, delimiter="\t"))
    if persona in {"proplus", "roast", "sunba"}:
        with (DATASET / "persona/interaction.tsv").open() as stream:
            cases.extend(csv.DictReader(stream, delimiter="\t"))
    if args.audit:
        controls = (DATASET / "corpus/chat-controls.jsonl").read_text().splitlines()
        audit = [r for r in map(json.loads, controls) if r["split"] == "audit"][:40]
        cases = [dict(scene=r["question"], control=r["text"], source=r["source"], split="audit")
                 for r in audit]
    if args.expand:
        controls = map(json.loads, (DATASET / "corpus/chat-controls.jsonl").read_text().splitlines())
        cases = [dict(scene=r["question"], control=r["text"], source=r["source"], split="dev")
                 for r in controls if r["split"] == "train"][:256]
    cache = ROOT / "build/persona-api"
    cache.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda r: collect(r["scene"], prompt, cache), cases))
    records = [dict(persona=persona, **case, **response) for case, response in zip(cases, results)]
    filename = "persona.jsonl" if persona == "xiaojingyu" else f"{persona}.jsonl"
    path = DATASET / "corpus" / filename
    if args.audit or args.expand:
        path = DATASET / "corpus" / ("audit" if args.audit else "expanded") / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
    tmp.replace(path)


if __name__ == "__main__":
    main()
