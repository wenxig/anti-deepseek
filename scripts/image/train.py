"""Train a supervised binary head over frozen CLIP image and prompt features."""
import json
import re

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from tokenizers import Tokenizer

from training_features import ASSETS, MODEL, features, pixels, probability, session, strongest_view
from extract import arguments, extract

PROMPTS = [
    "an anime girl with long dark blue hair fading to light blue and a whale tail",
    "a blue eyed whale girl with blue hair, wearing a navy maid dress with a white apron",
    "a chibi blue haired whale maid with a white frilled headband",
    "an illustration of another anime character",
]


def text_anchors():
    tokenizer = Tokenizer.from_file(str(ASSETS / "tokenizer.json"))
    encoder = session(ASSETS / "text.onnx")
    anchors = []
    for prompt in PROMPTS:
        ids = np.array([tokenizer.encode(prompt).ids], dtype=np.int64)
        v = encoder.run(["text_embeds"], {"input_ids": ids})[0][0]
        anchors.append(v / np.linalg.norm(v))
    return anchors


def partition(records, reference, with_others):
    # Connected components keep chains of perceptually similar files in one fold.
    hashes = [r[4] for r in records]
    rows, cols = [], []
    for i, value in enumerate(hashes):
        for j in range(i):
            if (value ^ hashes[j]).bit_count() <= 8:
                rows.append(i)
                cols.append(j)
    # Group visually verified variants even when added captions or mirroring change the hash.
    positive_names = {r[0].stem: i for i, r in enumerate(records) if r[1]}
    variants = [("003", "3470"), ("015", "047"), ("029", "046"), ("037", "414"),
                ("057", "deepseek"), ("259", "320"), ("2727", "deepseek-turnaround")]
    for left, right in variants:
        if left in positive_names and right in positive_names:
            rows.append(positive_names[left])
            cols.append(positive_names[right])
    # Multiple pages and renamed copies from one Pixiv artwork belong together.
    artwork = {}
    for i, (path, label, *_) in enumerate(records):
        match = re.match(r"pixiv-(\d+)_p\d+", path.stem)
        if label and match:
            first = artwork.setdefault(match[1], i)
            rows.append(first)
            cols.append(i)
    graph = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(hashes), len(hashes)))
    _, groups = connected_components(graph, directed=False)
    labels = np.array([r[1] for r in records])
    split = np.full(len(labels), "train", dtype="<U12")
    rng = np.random.default_rng(4207)
    negative = np.unique(groups[labels == 0])
    positive = np.unique(groups[labels == 1])
    if np.intersect1d(negative, positive).size:
        raise ValueError("Perceptually similar photos have conflicting labels. Review source folders.")
    mixed = np.unique(groups[with_others])
    for members in (negative, np.setdiff1d(positive, mixed), mixed):
        pool = rng.permutation(members[members != groups[reference]])
        n = min(max(1, round(len(members) * .20)), max(0, (len(pool) - 1) // 2))
        for name, chosen in [("test", pool[:n]), ("validation", pool[n:2*n])]:
            split[np.isin(groups, chosen)] = name
    return split, groups


def metrics(labels, scores):
    tn, fp, fn, tp = confusion_matrix(labels, scores >= .5, labels=[0, 1]).ravel().tolist()
    return dict(tp=tp, fn=fn, tn=tn, fp=fp, recall=tp/(tp+fn), specificity=tn/(tn+fp),
                precision=tp/max(1,tp+fp), accuracy=(tp+tn)/len(labels),
                averagePrecision=float(average_precision_score(labels, scores)),
                rocAuc=float(roc_auc_score(labels, scores)))


def main():
    args = arguments()
    records = extract(args.positive, args.negative, args.negative_limit)
    reference = next(i for i, r in enumerate(records) if r[0] == args.positive / "deepseek-turnaround.webp")
    with_others = np.array([bool(r[1]) and r[0].is_relative_to(args.positive / "with-others") for r in records])
    split, groups = partition(records, reference, with_others)
    vectors = np.stack([r[3] for r in records])
    labels = np.array([r[1] for r in records])
    anchors = np.stack([vectors[reference], *text_anchors()])
    x = features(vectors, anchors)
    train, valid, test = (split == name for name in ("train", "validation", "test"))
    head = LogisticRegression(C=4, class_weight="balanced", max_iter=1000).fit(x[train], labels[train])
    # Sigmoid calibration only sees held-out validation scores and labels.
    model = dict(anchors=anchors, weight=head.coef_[0], bias=head.intercept_.item())
    encoder = session(ASSETS / "encoder.onnx")
    raw = np.full(len(labels), np.nan)
    for number, i in enumerate(np.flatnonzero(valid | test), start=1):
        raw[i] = strongest_view(encoder, pixels(records[i][0]), model, vectors[i])
        if number % 100 == 0:
            print(f"Scored {number} held-out images", flush=True)
    calibration = LogisticRegression(C=1).fit(raw[valid, None], labels[valid])
    model.update(slope=calibration.coef_.item(), offset=calibration.intercept_.item())
    MODEL.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(MODEL / "classifier.npz", **model)
    scores = probability(raw, model)
    report = dict(prompts=PROMPTS, reference=records[reference][2], partitionSeed=4207, negativeSampleLimit=args.negative_limit,
                  counts={s: dict(positive=int(sum(labels[split == s])), negative=int(sum(1-labels[split == s])),
                                  withOthers=int(np.sum(with_others & (split == s))),
                                  groups=len(np.unique(groups[split == s]))) for s in np.unique(split)},
                  validation=metrics(labels[valid], scores[valid]), test=metrics(labels[test], scores[test]),
                  withOthersTest=dict(total=int(np.sum(test & with_others)),
                                      detected=int(np.sum(test & with_others & (scores >= .5)))),
                  testErrors=[dict(file=str(r[0].relative_to(args.positive if r[1] else args.negative)), label=r[1], present=float(scores[i])) for i,r in enumerate(records)
                              if test[i] and (scores[i] >= .5) != labels[i]])
    (MODEL / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    with (ASSETS / "split.jsonl").open("w") as f:
        for r, s, g in zip(records, split, groups):
            print(json.dumps(dict(file=str(r[0]), sha256=r[2], label=r[1], split=s, group=int(g)), ensure_ascii=False), file=f)
    print(json.dumps(report["test"], indent=2))


if __name__ == "__main__":
    main()
