import fs from 'node:fs';
import crypto from 'node:crypto';
import { readPersonaData } from './persona-data.mjs';
import { bilibiliComments } from './bilibili.mjs';
import path from 'node:path';
import { loadEmbeddings } from './embeddings.mjs';
import { features, margin, unpack, predict, embeddingScore, lengthDirection, dimension, weightCount } from './training-features.mjs';

const [, , output, ...inputs] = process.argv;
const out = output ?? 'inference/text';
const reportDir = output ?? 'training/text/results';
const readRows = file => fs.readFileSync(file, 'utf8').trim().split('\n').map(line => JSON.parse(line));
const splitDir = inputs[0] === '--splits' ? inputs[1] : null;
// Train the production-size linear control without opening the test split.
const fitOnly = splitDir && inputs.length === 3 && inputs[2] === '--fit-only';
if (inputs[0] === '--splits' && !(fitOnly || inputs.length === 2 || (inputs.length === 4 && inputs[2] === '--resume'))) {
  throw new Error('用法：train.mjs 输出目录 --splits 分区目录 [--resume style.json | --fit-only]');
}
const baseFile = splitDir && inputs[3] ? fs.readFileSync(inputs[3]) : null;
const base = baseFile && unpack(JSON.parse(baseFile));
const splitByVideo = splitDir && JSON.parse(fs.readFileSync(path.join(splitDir, 'videos.json'), 'utf8'));
function readSplit(split) {
  const rows = readRows(path.join(splitDir, split + '.jsonl'));
  if (rows.some(r => splitByVideo[r.question] !== split)) throw new Error('视频分区与清单不一致');
  return rows;
}
const records = splitDir ? (base || fitOnly ? ['train', 'valid'] : ['train', 'valid', 'test']).flatMap(readSplit)
  : inputs.length ? inputs.flatMap(readRows) : readPersonaData()
  .filter(r => r.split === 'dev')
  .flatMap(r => [
    { question: r.scene, text: r.control, label: 0, source: r.source },
    ...r.bubbles.map(text => ({ question: r.scene, text, label: 1, source: r.persona }))
  ]);
const priorities = splitDir ? Object.fromEntries(records.filter(r => r.label).map(r => [r.source, 1]))
  : { xiaojingyu: 8, proplus: 5, none: 1, roast: 1, sunba: 1, deepsleep: 0.5 };
const lengthPrior = base?.lengthPrior ?? 0.35;
const learningRate = base ? 0.06 : 0.12;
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
const heldTest = base || fitOnly ? null : partition(splitDir ? keys.filter(k => splitByVideo[k] === 'test') : keys.slice(0, n));
const valid = partition(splitDir ? keys.filter(k => splitByVideo[k] === 'valid') : keys.slice(n, 2 * n));
const train = partition(splitDir ? keys.filter(k => splitByVideo[k] === 'train') : keys.slice(2 * n));
const groupCount = split => keys.filter(k => splitByVideo[k] === split).length;
const groupCounts = splitDir
  ? { train: groupCount('train'), validation: groupCount('valid'), test: groupCount('test') }
  : { train: keys.length - 2 * n, validation: n, test: n };
if (!inputs.length) {
  const held = new Set([...valid, ...heldTest].map(r => r.text));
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
  const occupied = new Set([...train, ...valid, ...heldTest].map(r => r.text));
  for (const row of bilibiliComments()) {
    if (!occupied.has(row.text)) ({ train, valid, test: heldTest })[row.split].push(row);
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
if (base && (![2, 3].includes(base.version) || base.folded?.chars !== [...embeddings.rows.keys()].join(''))) {
  throw new Error('续训需要词表相同的 v2 或 v3 模型');
}
// Keep dense embeddings out of per-row Maps and reuse them across hash sizes.
const dense = new Map([...train, ...valid].map(r => [r.text, embeddings.mean(r.text)]));
const validationInfo = [];
let best, bestEpoch, bestQuality = -Infinity;
const orderedTrain = shuffle([...train]);
const hashSizes = base || fitOnly ? [base?.bins ?? 4194304] : [65536, 262144, 1048576, 4194304];
for (const fraction of base || fitOnly ? [1] : [0.5, 1]) for (const bins of hashSizes) {
  const pretrained = true;
  seed = 777;
  const sparseSize = bins + weightCount - dimension;
  const weights = new Float64Array(sparseSize + (pretrained ? embeddings.width : 0));
  const accumulator = new Float64Array(weights.length);
  const live = { weights, scale: 1, bias: base?.bias ?? 0 };
  // Restore sparse weights and fit a residual on top of the folded BERT scores.
  if (base) base.weights.forEach((v, i) => { weights[i] = v * base.scale; });
  function encode(text) {
    return { sparse: features(text, bins), vector: dense.get(text) };
  }
  function score({ sparse, vector }, model) {
    let value = margin(sparse, model);
    for (let i = 0; i < vector.length; i++) value += model.weights[sparseSize + i] * vector[i];
    return value;
  }
  function update(id, g) {
    accumulator[id] += g * g;
    weights[id] -= learningRate * g / Math.sqrt(accumulator[id] + 0.0001);
  }
  const subset = orderedTrain.slice(0, Math.ceil(train.length * fraction));
  const prepare = r => ({ ...r, x: encode(r.text), offset: lengthPrior * lengthDirection(r.text)
    + (base ? embeddingScore(r.text, base.lookup) : 0) });
  const samples = weightRows(subset).map(prepare);
  const validation = weightRows(valid).map(prepare);
  let biasAccumulator = 1, loss = Infinity, epochKept = 0, saved, bias;
  for (let epoch = 1; epoch <= 30; epoch++) {
    for (const { x, label, w, offset } of shuffle(samples)) {
      const prob = 1 / (1 + Math.exp(-(score(x, live) + offset)));
      const grad = (prob - label) * w;
      for (const [id, value] of x.sparse) update(id, grad * value);
      for (let i = 0; i < x.vector.length; i++) update(sparseSize + i, grad * x.vector[i]);
      biasAccumulator += grad * grad;
      live.bias -= learningRate * grad / Math.sqrt(biasAccumulator);
    }
    const error = validation.reduce((sum, r) => sum +
      Math.log1p(Math.exp((1 - 2 * r.label) * (score(r.x, live) + r.offset))) * r.w / validation.length, 0);
    if (base || fitOnly) console.error({ epoch, validationLoss: error });
    if (error < loss) {
      loss = error; saved = weights.slice(); bias = live.bias; epochKept = epoch;
    }
    if (epoch - epochKept >= 4) break;
  }
  const sparse = saved.subarray(0, sparseSize);
  const scale = sparse.reduce((m, w) => Math.max(m, Math.abs(w)), 0) / 127 || 1;
  const bytes = Int8Array.from(sparse, w => Math.round(w / scale));
  const packed = { version: 2, lengthPrior, bins, scale, bias, threshold: 0, weights: Buffer.from(bytes.buffer).toString('base64') };
  if (pretrained) packed.folded = embeddings.fold(saved.subarray(sparseSize), base?.lookup);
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
    const direct = score(validation[i].x, { weights: quantized, scale: 1, bias }) + validation[i].offset;
    maxError = Math.max(maxError, Math.abs(direct - scores[i].score));
  }
  if (!(maxError < 0.0001)) throw new Error('查表导出分数校验失败');
  console.error({ fraction, bins, epochKept, quality });
  validationInfo.push({ fraction, trainingRows: subset.length, bins, pretrained, trainedParameters: weights.length + 1,
    frozenEmbeddingParameters: pretrained ? embeddings.rows.size * embeddings.width : 0,
    epoch: epochKept, validationBalancedAccuracy: quality, maxExportError: maxError });
  if (fraction === 1 && quality > bestQuality) {
    best = packed; bestEpoch = epochKept; bestQuality = quality;
  }
}
if (fitOnly) {
  const inputs = Object.fromEntries(['train.jsonl', 'valid.jsonl', 'videos.json'].map(name =>
    [name, crypto.createHash('sha256').update(fs.readFileSync(path.join(splitDir, name))).digest('hex')]));
  fs.mkdirSync(out, { recursive: true });
  const data = JSON.stringify(best);
  const sha256 = crypto.createHash('sha256').update(data).digest('hex');
  fs.writeFileSync(path.join(out, 'style.json'), data);
  fs.writeFileSync(path.join(out, 'validation.json'),
    JSON.stringify({ inputs, sha256, epoch: bestEpoch, validationInfo }, null, 2) + '\n');
  process.exit(0);
}
const model = unpack(best);
const test = heldTest ?? readSplit('test');
if (base) {
  groupCounts.test = new Set(test.map(r => r.question)).size;
  if (new Set(test.map(r => r.label)).size !== 2 || test.some(r => dense.has(r.text))) {
    throw new Error('测试集必须有正负例且与训练集、验证集互斥');
  }
}
const matched = test.filter(r => r.text.length >= 96);
const resume = base && { sha256: crypto.createHash('sha256').update(baseFile).digest('hex'), learningRate };
const report = { ...(resume && { resume }), priorities, lengthPrior, validationInfo, selected: { bins: best.bins, pretrained: !!best.folded }, groups: groupCounts,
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
