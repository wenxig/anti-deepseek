// Training and offline inference share this exact extractor.
export const dimension = 8192;
const markers = ['首先', '其次', '最后', '总之', '因此', '例如', '举个例子', '建议',
  '你可以', '如果你', '简单来说', '取决于', '需要注意', '具体', '通常', '其实',
  '可能', '我觉得', '一般来说', '当然', '更适合', '换句话说', '比如', '总结'];

function hash(s) {
  let h = 2166136261;
  for (let i = 0; i < s.length; i++) h = Math.imul(h ^ s.charCodeAt(i), 16777619);
  return h >>> 0;
}

export function features(raw, bins = dimension) {
  // Sample bounded windows throughout long passages. Never join unrelated n-grams.
  const width = 160;
  const windows = raw.length <= width * 3 ? [raw] : [
    raw.slice(0, width), raw.slice((raw.length - width) / 2, (raw.length + width) / 2),
    raw.slice(-width)
  ];
  const counts = new Map();
  for (let s of windows) {
    s = s.normalize('NFKC').toLowerCase().replace(/chatgpt|deepseek|openai|深度求索/g, '')
      .replace(/[0-9]+/g, '0').replace(/\r\n?/g, '\n').replace(/[ \t]+/g, ' ').trim();
    for (let i = 0; i < s.length; i++) {
      for (let n = 1; n <= 3 && i + n <= s.length; n++) {
        const key = hash(s.slice(i, i + n)) & (bins - 1);
        counts.set(key, 1 + (counts.get(key) || 0));
      }
    }
    for (let i = 0; i < markers.length; i++) {
      if (s.includes(markers[i])) counts.set(bins + i, 3);
    }
  }
  let norm = 0;
  for (const [id, count] of counts) {
    const value = Math.log1p(count);
    counts.set(id, value);
    norm += value * value;
  }
  norm = Math.sqrt(norm) || 1;
  for (const [id, value] of counts) counts.set(id, value / norm);
  return counts;
}

export const weightCount = dimension + markers.length;

export function unpack(model) {
  if (![1, 2].includes(model.version) && !(model.version === 3 &&
      Number.isFinite(model.shortThreshold) && model.shortThreshold >= model.threshold)) throw new Error('模型版本不匹配');
  const bytes = Uint8Array.from(atob(model.weights), c => c.charCodeAt(0));
  const bins = model.bins ?? dimension;
  if (bytes.length !== bins + markers.length) throw new Error('模型权重长度错误');
  const lookup = new Map();
  if (model.folded) {
    const data = Uint8Array.from(atob(model.folded.scores), c => c.charCodeAt(0));
    const scores = new Float32Array(data.buffer);
    const chars = Array.from(model.folded.chars);
    if (scores.length !== chars.length) throw new Error('字符查找表长度错误');
    chars.forEach((c, i) => lookup.set(c, scores[i]));
  }
  return { ...model, bins, lookup, weights: new Int8Array(bytes.buffer) };
}

export function margin(vector, model) {
  let sum = 0;
  for (const [id, value] of vector) sum += model.weights[id] * value;
  return model.bias + model.scale * sum;
}

export function embeddingChars(text) {
  const window = text.length <= 480 ? text : text.slice(0, 160) +
    text.slice((text.length - 160) / 2, (text.length + 160) / 2) + text.slice(-160);
  return Array.from(window.normalize('NFKC').toLowerCase());
}

export function lengthDirection(raw) {
  let count = 0;
  for (const char of raw) {
    if (!/\s/u.test(char) && ++count > 15) return 1;
  }
  return Math.sign(count - 15);
}

export function embeddingScore(raw, lookup) {
  let total = 0, count = 0;
  for (const c of embeddingChars(raw)) {
    const v = lookup.get(c);
    if (v !== undefined) { total += v; count++; }
  }
  return total / Math.max(1, count);
}

export function predict(text, model) {
  if (typeof text !== 'string' || !text.trim()) throw new Error('请输入一段文本');
  const raw = text.trim();
  let score = margin(features(raw, model.bins), model);
  if (model.folded) score += embeddingScore(raw, model.lookup);
  if (model.lengthPrior) score += model.lengthPrior * lengthDirection(raw);
  const threshold = model.version === 3 && Array.from(raw).length <= 24
    ? model.shortThreshold : model.threshold;
  return { likeDeepSeek: score >= threshold, score, threshold };
}
