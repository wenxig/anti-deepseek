"""Character sequence model and metrics shared by training and offline evaluation."""
import hashlib
from itertools import groupby
import json
import math
from pathlib import Path
import unicodedata


LENGTH = 128
HEAD = 80
# Zero is padding. The other special IDs represent unknown, start, end and gap.
FIRST_CHAR = 5
# Match the Rust detector's ECMAScript whitespace, including byte order marks.
SPACE = '\t\n\v\f\r \xa0\u1680\u2028\u2029\u202f\u205f\u3000\ufeff' + ''.join(
    chr(c) for c in range(0x2000, 0x200b))


def read_split(directory, split):
    manifest = json.loads((directory / 'videos.json').read_text())
    with (directory / f'{split}.jsonl').open(encoding='utf-8') as file:
        rows = [json.loads(line) for line in file]
    if not rows or any(manifest.get(r['question']) != split or not r['text'].strip(SPACE)
                       or r.get('mode') == 'targeted' for r in rows):
        raise ValueError(f'Invalid rows or video assignment in {split}')
    if {r['label'] for r in rows} != {0, 1}:
        raise ValueError(f'Both labels are required in {split}')
    return rows


def text_keys(rows):
    keys = {''.join(unicodedata.normalize('NFKC', r['text']).casefold().split()) for r in rows}
    if len(keys) != len(rows):
        raise ValueError('Duplicate text within split')
    return keys


def encode(text, vocab):
    text = text.strip(SPACE)
    if not text:
        raise ValueError('Empty comment')
    if len(text) > LENGTH - 2:
        ids = [vocab.get(c, 1) for c in text[:HEAD]] + [4]
        ids.extend(vocab.get(c, 1) for c in text[-(LENGTH - HEAD - 3):])
    else:
        ids = [vocab.get(c, 1) for c in text]
    return [2, *ids, 3] + [0] * (LENGTH - len(ids) - 2)


def inputs(rows, chars):
    import numpy as np
    vocab = {c: i for i, c in enumerate(chars, FIRST_CHAR)}
    return np.asarray([encode(r['text'], vocab) for r in rows], dtype=np.int64)


def ranking(labels, scores, budget=0.01):
    """Average precision. Only choose an operating point if a budget is given."""
    pairs = sorted(zip(map(float, scores), map(int, labels), strict=True), reverse=True)
    positives = sum(label for _, label in pairs)
    negatives = len(pairs) - positives
    if not positives or not negatives or not all(math.isfinite(s) for s, _ in pairs):
        raise ValueError('Expected finite scores and both classes')
    tp = fp = 0
    area = 0.0
    threshold = None if budget is None else math.nextafter(pairs[0][0], math.inf)
    # Only complete ties may be selected by the deployed >= comparison.
    for score, tied in groupby(pairs, key=lambda pair: pair[0]):
        last = tp
        for _, label in tied:
            tp += label
            fp += 1 - label
        area += (tp - last) * tp / (tp + fp)
        if budget is not None and fp <= budget * negatives:
            threshold = score
    return area / positives, threshold


def metrics(labels, scores, threshold):
    tp = fp = 0
    positives = int(sum(labels))
    negatives = len(labels) - positives
    for label, score in zip(labels, scores, strict=True):
        if score >= threshold:
            tp += int(label)
            fp += 1 - int(label)
    return dict(tp=tp, fp=fp, fn=positives-tp, tn=negatives-fp,
                recall=tp/positives, fpr=fp/negatives, precision=tp/max(tp+fp, 1))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
