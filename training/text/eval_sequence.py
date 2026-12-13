"""Calibrate on validation or evaluate frozen text models on held-out videos."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
import onnx
import onnxruntime as ort

from sequence import HEAD, LENGTH, digest, inputs, metrics, ranking, read_split, text_keys

BASE = Path('inference/text/style.json')
SCORER = Path(__file__).with_name('score_linear.mjs')
REVIEW_BUDGET = 0.001


def sequence_scores(path, rows):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(path), options, providers=['CPUExecutionProvider'])
    meta = session.get_modelmeta().custom_metadata_map
    if (meta.get('format') != 'anti-deepseek-sequence-v3'
            or int(meta['length']) != LENGTH or int(meta['head']) != HEAD):
        raise ValueError('Incompatible model metadata')
    ids = inputs(rows, meta['chars'])
    scores = np.concatenate([session.run(['score'], {'ids': x})[0] for x in
                             np.array_split(ids, (len(ids)+127)//128)])
    return meta, scores.astype(float)


def compare(directory, path, calibrate):
    split = 'valid' if calibrate else 'test'
    seen = set()
    for part in (('train', 'valid') if calibrate else ('train', 'valid', 'test')):
        rows = read_split(directory, part)
        keys = text_keys(rows)
        if seen & keys:
            raise ValueError(f'Overlapping text in {part}')
        seen.update(keys)
    source = directory / f'{split}.jsonl'
    y = np.array([r['label'] for r in rows])
    meta, cnn = sequence_scores(path, rows)
    first = json.loads(subprocess.check_output(['node', SCORER, BASE, source]))
    linear = np.asarray(first['scores'])
    gate = first['threshold']
    review = linear >= gate
    combined = np.where(review, linear + cnn, linear)
    if calibrate:
        _, strict = ranking(y, combined, REVIEW_BUDGET)
        if strict < gate:
            raise ValueError('Review must not accept comments skipped by the first stage')
        meta.update(baseSha256=digest(BASE), baseThreshold=str(gate), reviewThreshold=str(strict),
                    linearStrict=str(ranking(y, linear, REVIEW_BUDGET)[1]),
                    linearBalanced=str(ranking(y, linear, 0.01)[1]))
        graph = onnx.load(path)
        onnx.helper.set_model_props(graph, meta)
        onnx.checker.check_model(graph, full_check=True)
        onnx.save(graph, calibrate)
    elif meta.get('baseSha256') != digest(BASE):
        raise ValueError('Calibrate against the current linear model first')

    result = dict(split=split, rows=len(rows), reviewed=int(review.sum()), dataSha256=digest(source),
                  sha256=digest(calibrate or path), baseSha256=digest(BASE))
    for name, scores, threshold in [
        ('linearDefault', linear, gate), ('linear1pct', linear, float(meta['linearBalanced'])),
        ('cnn1pct', cnn, float(meta['threshold'])), ('linearStrict', linear, float(meta['linearStrict'])),
        ('reviewStrict', combined, float(meta['reviewThreshold'])),
    ]:
        ap, _ = ranking(y, scores, budget=None)
        result[name] = dict(threshold=threshold, ap=ap, **metrics(y, scores, threshold))
        groups = {}
        for r, score in zip(rows, scores, strict=True):
            group = groups.setdefault(r['source'], dict(total=0, predictedPositive=0))
            group['total'] += 1
            group['predictedPositive'] += int(score >= threshold)
        result[name]['sources'] = groups
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('splits', type=Path)
    parser.add_argument('model', type=Path)
    parser.add_argument('--calibrate', type=Path, metavar='OUTPUT', help='Use only validation to set review thresholds')
    args = parser.parse_args()
    print(json.dumps(compare(args.splits, args.model, args.calibrate), indent=2, ensure_ascii=False))
