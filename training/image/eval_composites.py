"""Probe sensitivity to a smaller subject using only held-out source images."""
import json

import numpy as np
from PIL import Image

from training_features import ASSETS, DATASET, MODEL, RESULTS, pixels, probability, session, strongest_view


def main():
    records = [json.loads(line) for line in (DATASET / "split.jsonl").read_text().splitlines()]
    test = [r for r in records if r["split"] == "test"]
    positives = [r for r in test if r["label"]]
    negatives = [r for r in test if not r["label"]]
    rng = np.random.default_rng(9726)
    selected = [rng.choice(len(negatives), size=2, replace=False) for _ in positives]
    encoder = session(ASSETS / "encoder.onnx")
    report = {}
    with np.load(MODEL / "classifier.npz") as model:
        for side in (112, 56):
            tp = fp = 0
            for pos, (bg, fg) in zip(positives, selected):
                background = pixels(negatives[bg]["file"])
                xy = tuple(rng.integers(0, 225-side, size=2))
                for label, sample in [(1, pos), (0, negatives[fg])]:
                    image = background.copy()
                    image.paste(pixels(sample["file"]).resize((side, side), Image.Resampling.LANCZOS), xy)
                    score = probability(strongest_view(encoder, image, model), model)
                    if score >= .5:
                        tp += label
                        fp += 1 - label
            report[str((side/224)**2)] = dict(pairs=len(positives), tp=tp, fp=fp)
    (RESULTS / "composites.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
