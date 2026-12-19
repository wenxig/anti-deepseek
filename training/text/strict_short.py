"""Calibrate a stricter short-comment operating point without changing long decisions."""
import argparse
import json
from pathlib import Path

from compare_architectures import BASE, load_split, predict, PRIMARY
from eval_sequence import sequence_scores
from sequence import SPACE, digest, metrics, ranking

LIMIT = 24
BUDGET = 0.0005


def short(text):
    return len(text.strip(SPACE)) <= LIMIT


def threshold(text, base, strict):
    return max(base, strict) if short(text) else base


def compare(root, split):
    out = root / 'self-kd'
    calibration = out / 'short-valid.json'
    frozen = json.loads(calibration.read_text()) if split == 'test' else None
    kd = json.loads((out / 'valid.json').read_text())
    rows = load_split(root / 'splits', split)
    original, signatures = predict(root, rows, split, [])
    scores = {k: original[k] for k in ('shipped', 'linear', 'cnn', 'hybrid')}
    for name in ('kd30', 'kd70'):
        path = out / name / 'sequence.onnx'
        signatures[name] = digest(path)
        if signatures[name] != kd['signatures'][name]['sha256']:
            raise ValueError('Student changed')
        _, scores[name] = sequence_scores(path, rows)
    if frozen and signatures != frozen['signatures']:
        raise ValueError('Models or validation data changed')
    mask = [short(r['text']) for r in rows]
    labels = [r['label'] for r in rows]
    sy = [y for y, keep in zip(labels, mask) if keep]
    results = {}
    for name, values in scores.items():
        base = (json.loads(BASE.read_text())['threshold'] if name == 'shipped'
                else kd['all'][name]['thresholds'][PRIMARY])
        if frozen:
            entry = frozen['results'][name]
            if base != entry['base']:
                raise ValueError('Changed base threshold')
            strict = entry['strict']
        else:
            strict = max(base, ranking(sy, values[mask], BUDGET)[1])
        decisions = [s >= threshold(r['text'], base, strict) for r, s in zip(rows, values, strict=True)]
        results[name] = dict(base=base, strict=strict, before=metrics(labels, values, base),
                             after=metrics(labels, decisions, 0.5),
                             shortBefore=metrics(sy, values[mask], base),
                             shortAfter=metrics(sy, values[mask], strict))
        print(name, strict, results[name]['shortAfter'], flush=True)
    report = dict(limit=LIMIT, budget=BUDGET, signatures=signatures,
                  data=digest(root / 'splits' / f'{split}.jsonl'), results=results)
    (out / f'short-{split}.json').write_text(json.dumps(report, indent=2) + '\n')


def package(root):
    import shutil
    out = root / 'self-kd'
    cal = json.loads((out / 'short-valid.json').read_text())
    folder = root / 'models/strict'
    folder.mkdir(exist_ok=True)
    model = json.loads((root / 'models/style.json').read_text())
    linear = cal['results']['linear']
    manifest = json.loads((root / 'models/ensemble.json').read_text())
    if digest(root / 'models/style.json') != manifest['sha256']['style.json']:
        raise ValueError('Linear model changed')
    if model['threshold'] != linear['base'] or cal['limit'] != LIMIT:
        raise ValueError('Invalid base model or length boundary')
    model.update(version=3, shortThreshold=linear['strict'])
    (folder / 'style.json').write_text(json.dumps(model, separators=(',', ':')))
    for name in ('kd30', 'kd70'):
        path = out / name / 'sequence.onnx'
        if digest(path) != cal['signatures'][name]:
            raise ValueError('Student changed')
        shutil.copyfile(path, folder / f'{name}.onnx')
    for file in ('short-valid', 'short-test', 'valid', 'test', 'benchmark'):
        shutil.copyfile(out / f'{file}.json', folder / f'{file}.json')


def score(folder, name, source):
    from score_ensemble import predict as ensemble
    cal = json.loads((folder / 'short-valid.json').read_text())
    rule = cal['results'][name]
    with source.open() as f:
        rows = [json.loads(line) for line in f]
    if not rows:
        return
    if name == 'hybrid':
        models = folder.parent
        manifest = json.loads((models / 'ensemble.json').read_text())
        selected = json.loads((folder / 'valid.json').read_text())
        if digest(models / 'ensemble.json') != selected['signatures'][selected['selected']]['teacher']:
            raise ValueError('Teacher changed')
        if manifest['thresholds'][name] != rule['base']:
            raise ValueError('Threshold mismatch')
        values = (r['score'] for r in ensemble(models, source, name))
    else:
        path = folder / f'{name}.onnx'
        if digest(path) != cal['signatures'][name]:
            raise ValueError('Student changed')
        _, values = sequence_scores(path, rows)
    for row, value in zip(rows, values, strict=True):
        t = threshold(row['text'], rule['base'], rule['strict'])
        yield dict(score=float(value), threshold=t, likeDeepSeek=bool(value >= t))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('stage', choices=['valid', 'test', 'package', 'score'])
    parser.add_argument('--model', choices=['hybrid', 'kd30', 'kd70'], default='hybrid')
    parser.add_argument('--source', type=Path)
    args = parser.parse_args()
    if args.stage == 'package':
        package(args.root)
    elif args.stage == 'score':
        if not args.source:
            parser.error('score requires --source')
        for result in score(args.root, args.model, args.source):
            print(json.dumps(result))
    else:
        compare(args.root, args.stage)
