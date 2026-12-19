"""Score a JSONL file containing one text field per record with a calibrated ensemble."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np

from eval_sequence import SCORER, sequence_scores
from sequence import digest

ENCODERS = ('cnn', 'multiscale', 'attention')


def combine(scores):
    # Average raw logits within the neural branch, then give each branch equal weight.
    neural = sum(scores[name] for name in ENCODERS) / len(ENCODERS)
    combined = dict(neural=neural)
    if 'linear' in scores:
        combined['hybrid'] = (scores['linear'] + neural) / 2
    return combined


def predict(folder, source, name):
    metadata = json.loads((folder / 'ensemble.json').read_text())
    for file, sha in metadata['sha256'].items():
        if name == 'neural' and file == 'style.json':
            continue
        if digest(folder / file) != sha:
            raise ValueError(f'Incompatible ensemble component: {file}')
    with source.open() as f:
        rows = [json.loads(line) for line in f]
    if not rows:
        return
    scores = {k: sequence_scores(folder / f'{k}.onnx', rows)[1] for k in ENCODERS}
    if name == 'hybrid':
        linear = subprocess.check_output(['node', SCORER, folder / 'style.json', source])
        scores['linear'] = np.asarray(json.loads(linear)['scores'])
    threshold = metadata['thresholds'][name]
    for score in combine(scores)[name]:
        yield dict(likeDeepSeek=bool(score >= threshold), score=float(score), threshold=threshold)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('source', type=Path)
    parser.add_argument('--model', choices=['neural', 'hybrid'], default='hybrid')
    args = parser.parse_args()
    for result in predict(args.folder, args.source, args.model):
        print(json.dumps(result, allow_nan=False))
