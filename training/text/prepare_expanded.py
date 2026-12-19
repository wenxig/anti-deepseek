"""Combine the strict snapshot and new completed videos for architecture experiments."""
import argparse
from collections import defaultdict, Counter
import hashlib
import json
from pathlib import Path
import re
import unicodedata

from comment_text import strip_reply_prefix
from prepare_comments import save
from sequence import SPACE, read_split, text_keys

SPLITS = ('train', 'valid', 'test')


def cached_rows(cache, assigned, seen):
    selected = json.loads((cache / 'selected.json').read_text())
    videos = {}
    for area, uploaders in selected.items():
        for uploader in uploaders.values():
            for video in uploader['videos']:
                bv = video['bvid']
                path = cache / 'done' / f"{video['aid']}.json"
                if bv not in assigned and path.is_file():
                    videos[bv] = (area, path)
    for bv, (area, path) in sorted(videos.items()):
        for row in json.loads(path.read_text())['rows']:
            text = strip_reply_prefix(row['content'])
            text = re.sub(r'[@＠]?wenxig\b', '', text, flags=re.I | re.ASCII).strip(SPACE)
            key = ''.join(unicodedata.normalize('NFKC', text).casefold().split())
            if key and key not in seen:
                seen.add(key)
                yield dict(text=text, label=0, question=bv, source=area.removesuffix('区') + '区')


def assign(previous, areas):
    # Keep historical test/validation subsets unseen by the shipped baseline.
    groups = defaultdict(list)
    for bv, area in areas.items():
        groups[bv in previous, area].append(bv)
    mapping = dict.fromkeys(areas, 'train')
    for (old, _), group in groups.items():
        for split, fraction in [('test', 0.05), ('valid', 0.10)]:
            candidates = [b for b in group if mapping[b] == 'train'
                          and (not old or previous[b] == split)]
            candidates.sort(key=lambda b: hashlib.sha256(f'20261219/{split}/{b}'.encode()).digest())
            for b in candidates[:round(len(group) * fraction)]:
                mapping[b] = split
    return mapping


def prepare(strict, delta, output, cache=None):
    previous = json.loads((strict / 'videos.json').read_text())
    rows = [r for s in SPLITS for r in read_split(strict, s)]
    seen = text_keys(rows)
    if cache:
        new = list(cached_rows(cache, previous, seen))
        if not new:
            raise ValueError('No new completed videos')
        delta.parent.mkdir(exist_ok=True, parents=True)
        if delta.exists():
            raise FileExistsError(delta)
        save(delta, new)
    else:
        with delta.open() as f:
            new = [json.loads(line) for line in f]
        if not new or text_keys(new) & seen:
            raise ValueError('Empty or overlapping supplement')
    if any(r['label'] != 0 or r['question'] in previous for r in new):
        raise ValueError('Expected only new human videos')
    rows.extend(new)
    areas = {r['question']: r['source'] for r in rows if not r['label']}
    if previous.keys() - areas.keys():
        raise ValueError('Missing human source for a historical video')
    mapping = assign(previous, areas)
    output.mkdir(parents=True, exist_ok=False)
    (output / 'videos.json').write_text(json.dumps(mapping, indent=2) + '\n')
    for split in SPLITS:
        part = [r for r in rows if mapping[r['question']] == split]
        save(output / (split + '.jsonl'), part)
        videos = {r['question'] for r in part}
        print(split, Counter(r['label'] for r in part), len(videos), 'videos, new',
              len(videos - previous.keys()), 'videos', sum(r['question'] not in previous for r in part), 'rows')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('strict', type=Path)
    parser.add_argument('delta', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--cache', type=Path, help='Create a new supplement from the collector cache')
    args = parser.parse_args()
    prepare(args.strict, args.delta, args.output, args.cache)
