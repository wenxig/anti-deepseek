"""Optional OjinjinNet pure-text reference scores. Supply its src on PYTHONPATH."""
import argparse
import hashlib
import json
from pathlib import Path

from ojinjinnet import OjinjinClassifier

from sequence import digest


def score(model, source, output):
    # Avoid label-sorted batches with dynamically quantized reference models.
    with source.open() as file:
        texts = [json.loads(line)['text'] for line in file]
    order = sorted(range(len(texts)), key=lambda i: hashlib.sha256(texts[i].encode()).digest())
    scores = [None] * len(texts)
    with OjinjinClassifier(model, num_threads=2) as classifier:
        for i in range(0, len(order), 1024):
            indices = order[i:i+1024]
            values = classifier.predict_logits([texts[j] for j in indices])
            for j, value in zip(indices, values, strict=True):
                scores[j] = float(value)
            print(source.stem, i + len(indices), "/", len(texts), flush=True)
    files = ('model_int8.onnx', 'vocab.txt', 'manifest.json', 'fusion_weights.json')
    result = dict(data=digest(source), model={name: digest(model / name) for name in files},
                  scores=scores)
    output.write_text(json.dumps(result, allow_nan=False) + '\n')
    print(output, len(scores), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    score(args.model, args.source, args.output)
