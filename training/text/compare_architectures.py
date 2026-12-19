"""Freeze validation thresholds, then compare text models on the same held-out videos."""
import argparse
import json
import random
from pathlib import Path
import subprocess

import numpy as np
import onnx

from eval_sequence import SCORER, sequence_scores
from score_ensemble import ENCODERS, combine
from sequence import digest, metrics, ranking, read_split, text_keys

BASE = Path(__file__).parent / 'results/previous/style.json'
BUDGETS = {'0.1%': 0.001, '0.5%': 0.005, '1%': 0.01}
PRIMARY = '0.5%'


def load_split(directory, split):
    seen = set()
    for part in ('train', 'valid', 'test'):
        rows = read_split(directory, part)
        keys = text_keys(rows)
        if keys & seen:
            raise ValueError(f'Text overlap in {part}')
        seen.update(keys)
        if part == split:
            return rows
    raise ValueError(split)


def predict(root, rows, split, references):
    directory = root / 'splits'
    source = directory / (split + '.jsonl')
    inputs = {s: digest(directory / s) for s in ('train.jsonl', 'valid.jsonl', 'videos.json')}
    signatures = dict(inputs=inputs, shipped=digest(BASE))
    scores = {}
    for name in ('shipped', 'linear', *ENCODERS):
        path = BASE if name == 'shipped' else root / name / (
            'sequence.onnx' if name in ENCODERS else 'style.json')
        if name != 'shipped':
            history = json.loads((path.parent / 'validation.json').read_text())
            if history['inputs'] != inputs or history['sha256'] != digest(path):
                raise ValueError(f'Inconsistent model or training data for {name}')
            signatures[name] = history['sha256']
        if name in ENCODERS:
            _, scores[name] = sequence_scores(path, rows)
        else:
            result = json.loads(subprocess.check_output(['node', SCORER, path, source]))
            scores[name] = np.asarray(result['scores'])
    scores.update(combine(scores))
    for name in references:
        result = json.loads((root / f'{name}-{split}.json').read_text())
        if result['data'] != digest(source):
            raise ValueError(f'Wrong reference inputs for {name}')
        signatures[name] = result['model']
        scores[name] = np.asarray(result['scores'])
    return scores, signatures


def evaluate(rows, scores, thresholds):
    y = [r['label'] for r in rows]
    ap, _ = ranking(y, scores, budget=None)
    if thresholds is None:
        thresholds = {name: ranking(y, scores, budget)[1] for name, budget in BUDGETS.items()}
    points = {name: metrics(y, scores, t) for name, t in thresholds.items()}
    groups = {}
    for r, score in zip(rows, scores, strict=True):
        length = 'short' if len(r['text'].strip()) <= 24 else 'long'
        for key in (r['source'], f"{length}/{r['label']}"):
            group = groups.setdefault(key, dict(total=0, hits=0))
            group['total'] += 1
            group['hits'] += int(score >= thresholds[PRIMARY])
    return dict(ap=ap, thresholds=thresholds, points=points, groups=groups)


def paired_intervals(rows, control, candidate):
    """Resample videos within each class. Thresholds stay frozen throughout."""
    rng = random.Random(20261219)
    intervals = {}
    for label, name in [(0, 'fpr'), (1, 'recall')]:
        groups = {}
        for r, a, b in zip(rows, control, candidate, strict=True):
            if r['label'] == label:
                g = groups.setdefault(r['question'], [0, 0])
                g[0] += int(b) - int(a)
                g[1] += 1
        videos = list(groups.values())
        deltas = []
        for _ in range(5000):
            sample = rng.choices(videos, k=len(videos))
            deltas.append(sum(x for x, _ in sample) / sum(n for _, n in sample))
        deltas.sort()
        intervals[name] = [deltas[125], deltas[4874]]
    return intervals


def compare(root, split, references):
    frozen = root / 'calibration.json'
    calibration = json.loads(frozen.read_text()) if split == 'test' else None
    directory = root / 'splits'
    rows = load_split(directory, split)
    scores, signatures = predict(root, rows, split, references)
    if calibration and signatures != calibration['signatures']:
        raise ValueError('Models, references or calibration inputs changed')
    results = {}
    for name, values in scores.items():
        thresholds = calibration['results'][name]['thresholds'] if calibration else None
        results[name] = evaluate(rows, values, thresholds)
        print(name, results[name]['ap'], results[name]['points'][PRIMARY], flush=True)
    y = [r['label'] for r in rows]
    default = metrics(y, scores['shipped'], json.loads(BASE.read_text())['threshold'])
    if calibration:
        selected = calibration['selected']
    else:
        selected = max(('linear', *ENCODERS, 'neural', 'hybrid'),
                       key=lambda k: (results[k]['points'][PRIMARY]['tp'], results[k]['ap']))
        linear = json.loads((root / 'linear/style.json').read_text())
        linear['threshold'] = results['linear']['thresholds'][PRIMARY]
        folder = root / 'models'
        folder.mkdir(exist_ok=True)
        (folder / 'style.json').write_text(json.dumps(linear, separators=(',', ':')))
        for name in ENCODERS:
            graph = onnx.load(root / name / 'sequence.onnx')
            meta = {item.key: item.value for item in graph.metadata_props}
            meta['threshold'] = str(results[name]['thresholds'][PRIMARY])
            onnx.helper.set_model_props(graph, meta)
            onnx.save(graph, folder / f'{name}.onnx')
        files = ['style.json', *(f'{k}.onnx' for k in ENCODERS)]
        bundle = dict(sha256={p: digest(folder / p) for p in files},
                      thresholds={k: results[k]['thresholds'][PRIMARY] for k in ('neural', 'hybrid')})
        (folder / 'ensemble.json').write_text(json.dumps(bundle, indent=2) + '\n')
    report = dict(split=split, data=digest(directory / f'{split}.jsonl'), signatures=signatures,
                  selected=selected, default=default, results=results)
    if calibration:
        detected = {name: values >= results[name]['thresholds'][PRIMARY]
                    for name, values in scores.items()}
        report['hybridMinusLinear95'] = paired_intervals(rows, detected['linear'], detected['hybrid'])
    path = root / 'test.json' if calibration else frozen
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    print('default', default, 'validation choice', selected)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('split', choices=['valid', 'test'])
    parser.add_argument('--references', nargs='+', choices=['nano', 'lite', 'pro'], default=[])
    args = parser.parse_args()
    compare(args.root, args.split, args.references)
