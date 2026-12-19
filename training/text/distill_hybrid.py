"""Train and evaluate a single character model against the frozen local ensemble."""
import argparse
import json
from pathlib import Path

from sequence import digest


def teach(root):
    from score_ensemble import predict
    source = root / 'splits/train.jsonl'
    folder = root / 'models'
    scores = [row['score'] for row in predict(folder, source, 'hybrid')]
    out = root / 'self-kd'
    out.mkdir(exist_ok=True)
    data = dict(data=digest(source), teacher=digest(folder / 'ensemble.json'), scores=scores)
    (out / 'teacher.json').write_text(json.dumps(data, allow_nan=False) + '\n')
    print('Training logits', len(scores))


WEIGHTS = {'kd30': 0.3, 'kd70': 0.7}
TEMPERATURE = 2.0


def soft_targets(scores):
    import math
    if not scores or not all(math.isfinite(z) for z in scores):
        raise ValueError('Invalid ensemble logits')
    return [1 / (1 + math.exp(max(-80, min(80, -z / TEMPERATURE)))) for z in scores]


def fit(root, name):
    from train_sequence import train
    out = root / 'self-kd'
    data = json.loads((out / 'teacher.json').read_text())
    if (data['data'] != digest(root / 'splits/train.jsonl')
            or data['teacher'] != digest(root / 'models/ensemble.json')):
        raise ValueError('Training set or teacher changed')
    targets = soft_targets(data['scores'])
    train(root / 'splits', out / name, 'cnn', 4, 0.005,
          distillation=(targets, WEIGHTS[name], TEMPERATURE))
    recipe = dict(teacher=data['teacher'], logits=digest(out / 'teacher.json'),
                  alpha=WEIGHTS[name], temperature=TEMPERATURE)
    (out / name / 'recipe.json').write_text(json.dumps(recipe, indent=2) + '\n')


def compare(root, split):
    from compare_architectures import PRIMARY, evaluate, load_split, paired_intervals, predict
    from eval_sequence import sequence_scores

    out = root / 'self-kd'
    frozen = json.loads((out / 'valid.json').read_text()) if split == 'test' else None
    rows = load_split(root / 'splits', split)
    original, signatures = predict(root, rows, split, [])
    scores = {k: original[k] for k in ('cnn', 'linear', 'hybrid')}
    for name in WEIGHTS:
        folder = out / name
        path = folder / 'sequence.onnx'
        recipe = json.loads((folder / 'recipe.json').read_text())
        history = json.loads((folder / 'validation.json').read_text())
        if (history['inputs'] != signatures['inputs'] or history['sha256'] != digest(path)
                or recipe['teacher'] != digest(root / 'models/ensemble.json')
                or recipe['logits'] != digest(out / 'teacher.json')):
            raise ValueError(f'Inconsistent artifacts for {name}')
        signatures[name] = dict(sha256=history['sha256'], epoch=history['epoch'], **recipe)
        _, scores[name] = sequence_scores(path, rows)
    if frozen and frozen['signatures'] != signatures:
        raise ValueError('Models or calibration data changed')
    mask = [len(r['text'].strip()) <= 24 for r in rows]
    report = dict(signatures=signatures, data=digest(root / 'splits' / f'{split}.jsonl'))
    for scope in ('all', 'short'):
        subset = rows if scope == 'all' else [r for r, keep in zip(rows, mask) if keep]
        results = {}
        for name, values in scores.items():
            thresholds = frozen[scope][name]['thresholds'] if frozen else None
            result = evaluate(subset, values if scope == 'all' else values[mask], thresholds)
            results[name] = result
            print(scope, name, result['points'][PRIMARY], flush=True)
        report[scope] = results
    if frozen:
        selected = frozen['selected']
        decisions = {k: v >= report['all'][k]['thresholds'][PRIMARY] for k, v in scores.items()}
        for name in ('cnn', 'hybrid'):
            report['deltaVs_' + name] = paired_intervals(rows, decisions[name], decisions[selected])
    else:
        selected = max(WEIGHTS, key=lambda n: (report['all'][n]['points'][PRIMARY]['tp'],
                                               report['all'][n]['ap']))
    report['selected'] = selected
    (out / f'{split}.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')


def benchmark(root):
    """Time whole offline batches, including file reads, model loading and encoding."""
    from statistics import median
    import subprocess
    import time
    from eval_sequence import SCORER, sequence_scores
    from score_ensemble import predict
    from sequence import metrics

    out = root / 'self-kd'
    report = json.loads((out / 'test.json').read_text())
    source = root / 'splits/test.jsonl'
    folder = root / 'models'
    selected = report['selected']
    student = out / selected / 'sequence.onnx'
    manifest = json.loads((folder / 'ensemble.json').read_text())
    sizes = dict(hybrid=sum((folder / f).stat().st_size for f in [*manifest['sha256'], 'ensemble.json']),
                 linear=(folder / 'style.json').stat().st_size, cnn=(folder / 'cnn.onnx').stat().st_size)
    sizes[selected] = student.stat().st_size
    with source.open() as f:
        labels = [json.loads(line)['label'] for line in f]

    def run(name):
        if name == 'hybrid':
            return [r['likeDeepSeek'] for r in predict(folder, source, name)]
        if name == 'linear':
            result = json.loads(subprocess.check_output(['node', SCORER, folder / 'style.json', source]))
            return [s >= result['threshold'] for s in result['scores']]
        with source.open() as f:
            rows = [json.loads(line) for line in f]
        meta, scores = sequence_scores(student if name == selected else folder / 'cnn.onnx', rows)
        return scores >= float(meta['threshold'])

    times = {name: [] for name in sizes}
    for i in range(4):
        for name in (list(sizes) if i % 2 == 0 else reversed(sizes)):
            start = time.monotonic()
            predictions = run(name)
            elapsed = time.monotonic() - start
            if metrics(labels, predictions, 0.5) != report['all'][name]['points']['0.5%']:
                raise ValueError(f'Benchmark decisions changed for {name}')
            if i:
                times[name].append(elapsed)
            print(i, name, round(elapsed, 3), flush=True)
    stats = {k: dict(bytes=sizes[k], seconds=v, medianSeconds=median(v)) for k, v in times.items()}
    (out / 'benchmark.json').write_text(json.dumps(dict(rows=len(labels), models=stats), indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('stage', choices=['teach', *WEIGHTS, 'valid', 'test', 'benchmark'])
    args = parser.parse_args()
    if args.stage == 'teach':
        teach(args.root)
    elif args.stage == 'benchmark':
        benchmark(args.root)
    elif args.stage in WEIGHTS:
        fit(args.root, args.stage)
    else:
        compare(args.root, args.stage)
