import fs from 'node:fs';
import { readPersonaData } from './persona-data.mjs';
import { bilibiliComments } from './bilibili.mjs';
import path from 'node:path';
import { loadEmbeddings } from './embeddings.mjs';
import { features, margin, unpack, predict, lengthDirection, dimension, weightCount } from './training-features.mjs';

const [, , output, ...inputs] = process.argv;
const out = output ?? 'inference/text';
const reportDir = output ?? 'training/text/results';
const readRows = file => fs.readFileSync(file, 'utf8').trim().split('\n').map(line => JSON.parse(line));
const records = inputs.length ? inputs.flatMap(readRows) : readPersonaData()
  .filter(r => r.split === 'dev')
  .flatMap(r => [
    { question: r.scene, text: r.control, label: 0, source: r.source },
    ...r.bubbles.map(text => ({ question: r.scene, text, label: 1, source: r.persona }))
  ]);
const priorities = { xiaojingyu: 8, proplus: 5, none: 1, roast: 1, sunba: 1, deepsleep: 0.5 };
const lengthPrior = 0.35;
if (!inputs.length) {
  for (const file of ['datasets/text/corpus/style.jsonl', 'datasets/text/corpus/instructions.jsonl']) {
    for (const row of readRows(file)) {
      if (row.label === 1) records.push({ ...row, source: 'none' });
    }
  }
}
const groups = new Map();
const seen = new Set();
for (const { question, text, label, source } of records) {
  if (!question?.trim() || !text?.trim() || ![0, 1].includes(label) || !source) {
    throw new Error('每行需要 question、text、source 和二元 label');
  }
  const cleaned = text.trim();
  const identity = JSON.stringify([cleaned, label, label ? source : null]);
  if (seen.has(identity)) continue;
  seen.add(identity);
  const key = question.trim();
  if (!groups.has(key)) groups.set(key, []);
  groups.get(key).push({ text: cleaned, label, source });
}

let seed = 20261207;
function shuffle(items) {
  for (let i = items.length - 1; i > 0; i--) {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    const j = Math.floor(seed / 4294967296 * (i + 1));
    [items[i], items[j]] = [items[j], items[i]];
  }
  return items;
}

const keys = shuffle([...groups.keys()].sort());
const n = Math.floor(keys.length * 0.2);
if (n < 2) throw new Error('至少需要十个独立题目');
function partition(keys) {
  const rows = keys.flatMap(k => groups.get(k));
  if (new Set(rows.map(r => r.label)).size !== 2) throw new Error('每个分区都需要正负例');
  return rows;
}
const test = partition(keys.slice(0, n));
const valid = partition(keys.slice(n, 2 * n));
const train = partition(keys.slice(2 * n));
if (!inputs.length) {
  const held = new Set([...valid, ...test].map(r => r.text));
  train.push(...readRows('datasets/text/corpus/chat-controls.jsonl').filter(r => r.split === 'train' && !held.has(r.text)));
  for (const file of ['datasets/text/corpus/expanded/persona.jsonl', 'datasets/text/corpus/expanded/proplus.jsonl']) {
    for (const row of readRows(file)) {
      for (const text of row.bubbles) {
        const id = JSON.stringify([text, 1, row.persona]);
        if (!held.has(text) && !seen.has(id)) {
          train.push({ text, question: row.scene, label: 1, source: row.persona });
          seen.add(id);
        }
      }
    }
  }
  const occupied = new Set([...train, ...valid, ...test].map(r => r.text));
  for (const row of bilibiliComments()) {
    if (!occupied.has(row.text)) ({ train, valid, test })[row.split].push(row);
  }
}

// Each positive source receives its specified total mass, independent of corpus size.
function weightRows(rows) {
  const counts = new Map();
  for (const r of rows) counts.set(r.label ? r.source : null, (counts.get(r.label ? r.source : null) || 0) + 1);
  const positiveMass = [...counts.keys()].reduce((s, k) => k === null ? s : s + (priorities[k] ?? 1), 0);
  return rows.map(r => ({ ...r, w: rows.length / 2 * (r.label
    ? (priorities[r.source] ?? 1) / (positiveMass * counts.get(r.source))
    : 1 / counts.get(null)) }));
}
function metrics(rows, model, transform = s => s) {
  let tp = 0, tn = 0, fp = 0, fn = 0;
  const sources = {};
  for (const r of rows) {
    const result = predict(transform(r.text), model).likeDeepSeek;
    if (r.label) result ? tp++ : fn++;
    else result ? fp++ : tn++;
    const group = sources[r.source] ??= { total: 0, predictedPositive: 0 };
    group.total++;
    group.predictedPositive += Number(result);
  }
  return { tp, tn, fp, fn, accuracy: (tp + tn) / rows.length,
    balancedAccuracy: (tp / (tp + fn) + tn / (tn + fp)) / 2,
    precision: tp / (tp + fp || 1), recall: tp / (tp + fn), sources };
}

const embeddings = loadEmbeddings();
const validationInfo = [];
let best, bestEpoch, bestQuality = -Infinity;
const orderedTrain = shuffle([...train]);
for (const fraction of [0.5, 1]) for (const bins of [65536, 262144, 1048576, 4194304]) {
  const pretrained = true;
  seed = 777;
  const sparseSize = bins + weightCount - dimension;
  const weights = new Float64Array(sparseSize + (pretrained ? embeddings.width : 0));
  const accumulator = new Float64Array(weights.length);
  const live = { weights, scale: 1, bias: 0 };
  const encode = text => {
    const x = features(text, bins);
    if (pretrained) embeddings.mean(text).forEach((v, i) => { if (v) x.set(sparseSize + i, v); });
    return x;
  };
  const subset = orderedTrain.slice(0, Math.ceil(train.length * fraction));
  const samples = weightRows(subset).map(r => ({ ...r, x: encode(r.text), offset: lengthPrior * lengthDirection(r.text) }));
  const validation = weightRows(valid).map(r => ({ ...r, x: encode(r.text), offset: lengthPrior * lengthDirection(r.text) }));
  let biasAccumulator = 1, loss = Infinity, epochKept = 0, saved, bias;
  for (let epoch = 1; epoch <= 30; epoch++) {
    for (const { x, label, w, offset } of shuffle(samples)) {
      const prob = 1 / (1 + Math.exp(-(margin(x, live) + offset)));
      const grad = (prob - label) * w;
      for (const [id, value] of x) {
        const g = grad * value;
        accumulator[id] += g * g;
        weights[id] -= 0.12 * g / Math.sqrt(accumulator[id] + 0.0001);
      }
      biasAccumulator += grad * grad;
      live.bias -= 0.12 * grad / Math.sqrt(biasAccumulator);
    }
    const error = validation.reduce((sum, r) => sum +
      Math.log1p(Math.exp((1 - 2 * r.label) * (margin(r.x, live) + r.offset))) * r.w / validation.length, 0);
    if (error < loss) {
      loss = error; saved = weights.slice(); bias = live.bias; epochKept = epoch;
    }
    if (epoch - epochKept >= 4) break;
  }
  const sparse = saved.subarray(0, sparseSize);
  const scale = sparse.reduce((m, w) => Math.max(m, Math.abs(w)), 0) / 127 || 1;
  const bytes = Int8Array.from(sparse, w => Math.round(w / scale));
  const packed = { version: 2, lengthPrior, bins, scale, bias, threshold: 0, weights: Buffer.from(bytes.buffer).toString('base64') };
  if (pretrained) packed.folded = embeddings.fold(saved.subarray(sparseSize));
  const deployed = unpack(packed);
  const scores = validation.map(r => ({ w: r.w, label: r.label, score: predict(r.text, deployed).score }));
  const thresholds = [...new Set([0, ...scores.map(s => s.score)])].sort((a,b) => Math.abs(a) - Math.abs(b));
  let quality = -1;
  for (const t of thresholds) {
    const recall = scores.reduce((s, r) => s + (r.label && r.score >= t ? r.w : 0), 0) * 2 / scores.length;
    const specificity = scores.reduce((s, r) => s + (!r.label && r.score < t ? r.w : 0), 0) * 2 / scores.length;
    if ((recall + specificity) / 2 > quality) {
      quality = (recall + specificity) / 2; packed.threshold = t;
    }
  }
  // Verify the compiled scorer against the direct floating-point embedding projection.
  let maxError = 0;
  const quantized = Float64Array.from(saved);
  bytes.forEach((v, i) => { quantized[i] = v * scale; });
  for (let i = 0; i < scores.length; i++) {
    const direct = margin(validation[i].x, { weights: quantized, scale: 1, bias }) + validation[i].offset;
    maxError = Math.max(maxError, Math.abs(direct - scores[i].score));
  }
  if (!(maxError < 0.0001)) throw new Error('查表导出分数校验失败');
  validationInfo.push({ fraction, trainingRows: subset.length, bins, pretrained, trainedParameters: weights.length + 1,
    frozenEmbeddingParameters: pretrained ? embeddings.rows.size * embeddings.width : 0,
    epoch: epochKept, validationBalancedAccuracy: quality, maxExportError: maxError });
  if (fraction === 1 && quality > bestQuality) {
    best = packed; bestEpoch = epochKept; bestQuality = quality;
  }
}
const model = unpack(best);
const matched = test.filter(r => r.text.length >= 96);
const report = { priorities, lengthPrior, validationInfo, selected: { bins: best.bins, pretrained: !!best.folded }, groups: { train: keys.length - 2 * n, validation: n, test: n },
  rows: { train: train.length, validation: valid.length, test: test.length }, epoch: bestEpoch,
  test: metrics(test, model), first96: metrics(test, model, s => s.slice(0, 96)),
  exactly96: new Set(matched.map(r => r.label)).size === 2 ?
    metrics(matched, model, s => s.slice(0, 96)) : null,
  plainText: metrics(test, model, s => s.replace(/[*#>`_\-]/g, '').replace(/\s+/g, ' ')) };
fs.mkdirSync(out, { recursive: true });
fs.writeFileSync(path.join(out, 'style.json'), JSON.stringify(best));
fs.mkdirSync(reportDir, { recursive: true });
fs.writeFileSync(path.join(reportDir, 'report.json'), JSON.stringify(report, null, 2) + '\n');
console.log(JSON.stringify(report, null, 2));
