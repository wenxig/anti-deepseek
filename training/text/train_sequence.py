"""Train a character encoder on video-disjoint comments. Never read the test split here."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from architectures import MultiScaleCNN, RichAttention
from sequence import FIRST_CHAR, HEAD, LENGTH, SPACE, digest, inputs, metrics, ranking, read_split, text_keys


def initial_vectors(chars):
    # Project the repository's existing Chinese BERT embeddings once, then fine-tune.
    root = Path('build/bert')
    if (digest(root / 'emb.f32') != '09c21768b78b7994c2e410b75d759030f09e41509da36f997011ccd4ec69fe6d'
            or digest(root / 'vocab.txt') != '45bbac6b341c319adc98a532532882e91a9cefc0329aa57bac9ae761c27b291c'):
        raise ValueError('BERT resource checksum mismatch')
    vocab = {s: i for i, s in enumerate((root / 'vocab.txt').read_text().split('\n'))}
    table = torch.from_numpy(np.fromfile(root / 'emb.f32', dtype='<f4').reshape(-1, 768))
    known = [(i, vocab[c]) for i, c in enumerate(chars, FIRST_CHAR) if c in vocab]
    indices, source = zip(*known)
    vectors = table[list(source)]
    vectors = vectors - vectors.mean(0)
    _, basis = torch.linalg.eigh(vectors.T @ vectors)
    projected = vectors @ basis[:, -32:]
    weights = torch.randn(len(chars) + FIRST_CHAR, 32) * 0.25
    weights[0].zero_()
    weights[list(indices)] = nn.functional.normalize(projected) * 2.0
    return weights


class SequenceCNN(nn.Module):
    def __init__(self, weights):
        super().__init__()
        self.embedding = nn.Embedding.from_pretrained(weights, freeze=False, padding_idx=0)
        self.dropout = nn.Dropout(0.18)
        self.local = nn.Conv1d(32, 48, 5, padding=2)
        self.context = nn.Conv1d(48, 48, 5, padding=2)
        self.head = nn.Sequential(nn.Linear(192, 48), nn.ReLU(), nn.Dropout(0.25), nn.Linear(48, 1))

    def forward(self, ids):
        mask = (ids != 0).unsqueeze(1).float()
        x = self.dropout(self.embedding(ids)).transpose(1, 2)
        local = self.local(x).relu() * mask
        context = self.context(local).relu() * mask
        both = torch.cat((local, context), dim=1)
        pooled = torch.cat((both.amax(2), both.sum(2) / mask.sum(2)), dim=1)
        return self.head(pooled).squeeze(1)


def batches(ids, training):
    # Group similar lengths. The padding mask makes trimming trailing zeros exact.
    lengths = (ids != 0).sum(1)
    groups = []
    for lower, upper in [(0, 24), (24, 48), (48, 80), (80, LENGTH)]:
        idx = ((lengths > lower) & (lengths <= upper)).nonzero().flatten()
        if training:
            idx = idx[torch.randperm(len(idx))]
        groups.extend((part, upper) for part in idx.split(192) if len(part))
    for j in (torch.randperm(len(groups)).tolist() if training else range(len(groups))):
        idx, end = groups[j]
        yield idx, ids[idx, :end]


@torch.no_grad()
def predict(model, ids):
    model.eval()
    scores = torch.empty(len(ids))
    for idx, batch in batches(ids, False):
        scores[idx] = model(batch)
    return scores.numpy()


MODELS = {'cnn': SequenceCNN, 'multiscale': MultiScaleCNN, 'attention': RichAttention}


def train(directory, out, architecture='cnn', epochs=12, budget=0.01, *, distillation=None):
    torch.manual_seed(20261213)
    torch.set_num_threads(2)
    train = read_split(directory, 'train')
    valid = read_split(directory, 'valid')
    if text_keys(train) & text_keys(valid):
        raise ValueError('Training and validation texts overlap')
    counts = Counter(c for r in train for c in r['text'].strip(SPACE))
    chars = ''.join(c for c, _ in counts.most_common(4096 - FIRST_CHAR))
    x = torch.from_numpy(inputs(train, chars))
    y = torch.tensor([r['label'] for r in train], dtype=torch.float32)
    vx = torch.from_numpy(inputs(valid, chars))
    vy = np.array([r['label'] for r in valid])
    model = MODELS[architecture](initial_vectors(chars))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    loss = nn.BCEWithLogitsLoss(pos_weight=torch.sqrt((1-y).sum() / y.sum()))
    if distillation is not None:
        targets, alpha, temperature = distillation
        if not 0 < alpha <= 1 or temperature <= 0 or len(targets) != len(y):
            raise ValueError('Invalid distillation parameters')
        soft = torch.tensor(targets, dtype=torch.float32)
        soft_loss = nn.BCEWithLogitsLoss()
    out.mkdir(parents=True, exist_ok=True)
    best = None
    history = []
    for epoch in range(1, epochs + 1):
        start = time.monotonic()
        model.train()
        for idx, batch in batches(x, True):
            optimizer.zero_grad()
            logits = model(batch)
            error = loss(logits, y[idx])
            if distillation is not None:
                kd = soft_loss(logits / temperature, soft[idx])
                error = (1 - alpha) * error + alpha * temperature**2 * kd
            error.backward()
            optimizer.step()
        scores = predict(model, vx)
        ap, threshold = ranking(vy, scores, budget)
        row = dict(epoch=epoch, ap=ap, threshold=threshold, **metrics(vy, scores, threshold))
        history.append(row)
        print(round(time.monotonic() - start, 1), row, flush=True)
        if best is None or ap > best['ap']:
            best = row
            torch.save(dict(architecture=architecture, model=model.state_dict(), optimizer=optimizer.state_dict(),
                            chars=chars, epoch=epoch, rng=torch.get_rng_state()), out / 'best.pt')
        elif epoch - best['epoch'] >= 3:
            break
    model.load_state_dict(torch.load(out / 'best.pt', map_location='cpu', weights_only=True)['model'])
    export(model.eval(), chars, vx, vy, directory, out, best, history, architecture, budget)


def export(model, chars, vx, vy, directory, out, best, history, architecture, budget):
    import onnx
    import onnxruntime as ort
    path = out / 'sequence.onnx'
    torch.onnx.export(model, vx[:1], str(path), input_names=['ids'], output_names=['score'],
                      dynamic_axes={'ids': {0: 'batch'}, 'score': {0: 'batch'}}, opset_version=13)
    graph = onnx.load(path)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(path.as_posix(), options, providers=['CPUExecutionProvider'])
    scores = np.concatenate([session.run(None, {'ids': x.numpy()})[0] for x in vx.split(128)])
    error = float(np.max(np.abs(scores - predict(model, vx))))
    if not error < 1e-4:
        raise ValueError(f'Export error {error}')
    ap, threshold = ranking(vy, scores, budget)
    onnx.helper.set_model_props(graph, dict(format='anti-deepseek-sequence-v3', chars=chars,
                                           length=str(LENGTH), head=str(HEAD), threshold=str(threshold)))
    onnx.checker.check_model(graph, full_check=True)
    onnx.save(graph, path)
    validation = dict(ap=ap, threshold=threshold, **metrics(vy, scores, threshold))
    report = dict(architecture=architecture, budget=budget, epoch=best['epoch'],
                  validation=validation, history=history, maxExportError=error,
                  sha256=digest(path), inputs={s: digest(directory / s) for s in
                  ['train.jsonl', 'valid.jsonl', 'videos.json']})
    (out / 'validation.json').write_text(json.dumps(report, indent=2) + '\n')
    print(report['validation'], 'max export error', error, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('splits', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--architecture', choices=MODELS, default='cnn')
    parser.add_argument('--epochs', type=int, default=12)
    parser.add_argument('--budget', type=float, default=0.01)
    args = parser.parse_args()
    if args.epochs < 1 or not 0 <= args.budget < 1:
        parser.error('Expected positive epochs and a false positive budget in [0, 1)')
    train(args.splits, args.output, args.architecture, args.epochs, args.budget)
