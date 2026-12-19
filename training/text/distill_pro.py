"""Controlled short-comment distillation of Pro into the trained character CNN."""
import argparse
import hashlib
import json
from pathlib import Path

from sequence import digest, read_split, text_keys


def short(row):
    return len(row['text'].strip()) <= 24


def sample(rows):
    eligible = [r for r in rows if short(r)]
    eligible.sort(key=lambda r: hashlib.sha256(('pro-kd/' + r['text']).encode()).digest())
    groups = [[r for r in eligible if r['label'] == y][:8192] for y in (0, 1)]
    if min(map(len, groups)) < 8192:
        raise ValueError('Insufficient short training comments')
    return [r for pair in zip(*groups) for r in pair]


def prepare(root):
    out = root / 'distill'
    out.mkdir(exist_ok=True)
    rows = sample(read_split(root / 'splits', 'train'))
    (out / 'short.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))


WEIGHTS = {'hard': 0.0, 'kd10': 0.1, 'kd30': 0.3}
TEMPERATURE = 2.0


def soft_targets(rows, logits):
    import math
    from statistics import median
    if len(rows) != len(logits) or not all(math.isfinite(z) for z in logits):
        raise ValueError('Invalid teacher scores')
    # Pro has a negative logit offset on local short texts. Estimate it on train only.
    center = sum(median(z for r, z in zip(rows, logits) if r['label'] == y)
                 for y in (0, 1)) / 2
    return center, [1 / (1 + math.exp(max(-80, min(80, (center-z)/TEMPERATURE)))) for z in logits]


def train(root):
    import numpy as np
    import torch
    from train_sequence import SequenceCNN, batches, predict, export
    from sequence import inputs, metrics, ranking

    directory = root / 'splits'
    out = root / 'distill'
    train_rows = read_split(directory, 'train')
    valid = read_split(directory, 'valid')
    if text_keys(train_rows) & text_keys(valid):
        raise ValueError('Train and validation overlap')
    with (out / 'short.jsonl').open() as f:
        rows = [json.loads(line) for line in f]
    if rows != sample(train_rows):
        raise ValueError('Unexpected distillation sample')
    valid = [r for r in valid if short(r)]
    teacher = json.loads((out / 'teacher.json').read_text())
    reference = json.loads((root / 'pro-valid.json').read_text())
    if teacher['data'] != digest(out / 'short.jsonl') or teacher['model'] != reference['model']:
        raise ValueError('Teacher or input mismatch')
    center, targets = soft_targets(rows, teacher['scores'])
    torch.set_num_threads(2)
    checkpoint = root / 'cnn/best.pt'
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    history = json.loads((root / 'cnn/validation.json').read_text())
    if state['architecture'] != 'cnn' or any(digest(directory / k) != v for k,v in history['inputs'].items()):
        raise ValueError('Incompatible starting CNN')
    chars = state['chars']
    x = torch.from_numpy(inputs(rows, chars))
    y = torch.tensor([r['label'] for r in rows], dtype=torch.float32)
    soft = torch.tensor(targets, dtype=torch.float32)
    vx = torch.from_numpy(inputs(valid, chars))
    vy = np.array([r['label'] for r in valid])
    loss = torch.nn.BCEWithLogitsLoss()
    for name, alpha in WEIGHTS.items():
        dest = out / name
        dest.mkdir(exist_ok=True)
        torch.manual_seed(20261219)
        model = SequenceCNN(state['model']['embedding.weight'].clone())
        model.load_state_dict(state['model'])
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.0005)
        records = []
        for epoch in range(1, 4):
            model.train()
            for idx, batch in batches(x, True):
                optimizer.zero_grad()
                z = model(batch)
                error = (1-alpha)*loss(z, y[idx]) + alpha*TEMPERATURE**2*loss(z/TEMPERATURE, soft[idx])
                error.backward()
                optimizer.step()
            scores = predict(model, vx)
            ap, t = ranking(vy, scores, 0.005)
            if not records or ap > max(r['ap'] for r in records):
                torch.save(model.state_dict(), dest / 'best.pt')
            records.append(dict(epoch=epoch, ap=ap, threshold=t, **metrics(vy, scores, t)))
            print(name, records[-1], flush=True)
        model.load_state_dict(torch.load(dest / 'best.pt', map_location='cpu', weights_only=True))
        export(model.eval(), chars, vx, vy, directory, dest, max(records, key=lambda r:r['ap']),
               records, 'cnn', 0.005)
    config = dict(checkpoint=digest(checkpoint), sample=teacher['data'], teacher=teacher['model'],
                  center=center, temperature=TEMPERATURE, weights=WEIGHTS)
    (out / 'training.json').write_text(json.dumps(config, indent=2) + '\n')


def compare(root, split):
    from compare_architectures import load_split, predict, evaluate, PRIMARY, paired_intervals
    from eval_sequence import sequence_scores
    from score_ensemble import combine

    out = root / 'distill'
    calibration = json.loads((out / 'valid.json').read_text()) if split == 'test' else None
    rows = load_split(root / 'splits', split)
    scores, signatures = predict(root, rows, split, ['pro'])
    mask = [short(r) for r in rows]
    rows = [r for r in rows if short(r)]
    scores = {k: v[mask] for k, v in scores.items()}
    models = {k: scores[k] for k in ('pro', 'cnn', 'hybrid')}
    for name in WEIGHTS:
        path = out / name / 'sequence.onnx'
        signatures[name] = digest(path)
        _, models[name] = sequence_scores(path, rows)
        models['hybrid_' + name] = combine(dict(scores, cnn=models[name]))['hybrid']
    if calibration and calibration['signatures'] != signatures:
        raise ValueError('Models or validation data changed')
    results = {}
    for name, values in models.items():
        thresholds = calibration['results'][name]['thresholds'] if calibration else None
        results[name] = evaluate(rows, values, thresholds)
        print(split, name, results[name]['points'][PRIMARY], flush=True)
    selected = calibration['selected'] if calibration else max(
        ('kd10', 'kd30'), key=lambda k: results['hybrid_' + k]['points'][PRIMARY]['tp'])
    report = dict(selected=selected, signatures=signatures, results=results,
                  data=digest(root / 'splits' / (split + '.jsonl')))
    if calibration:
        decisions = {k: v >= results[k]['thresholds'][PRIMARY] for k, v in models.items()}
        for k in ('hybrid', 'hybrid_hard'):
            report['deltaVs_' + k] = paired_intervals(rows, decisions[k], decisions['hybrid_' + selected])
    (out / (split + '.json')).write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('stage', choices=['prepare', 'train', 'valid', 'test'])
    args = parser.parse_args()
    if args.stage == 'prepare':
        prepare(args.root)
    elif args.stage == 'train':
        train(args.root)
    else:
        compare(args.root, args.stage)
