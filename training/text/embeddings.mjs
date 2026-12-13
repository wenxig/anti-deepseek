import fs from 'node:fs';
import crypto from 'node:crypto';
import { embeddingChars } from './training-features.mjs';

export function loadEmbeddings() {
  const buffer = fs.readFileSync('build/bert/emb.f32');
  const vocab = fs.readFileSync('build/bert/vocab.txt');
  for (const [b, digest] of [
    [buffer, '09c21768b78b7994c2e410b75d759030f09e41509da36f997011ccd4ec69fe6d'],
    [vocab, '45bbac6b341c319adc98a532532882e91a9cefc0329aa57bac9ae761c27b291c']
  ]) {
    if (crypto.createHash('sha256').update(b).digest('hex') !== digest) {
      throw new Error('BERT 资源校验失败');
    }
  }
  const table = new Float32Array(buffer.buffer, buffer.byteOffset, buffer.length / 4);
  const width = 768, rows = new Map();
  vocab.toString().trimEnd().split('\n').forEach((word, id) => {
    if (Array.from(word).length !== 1) return;
    const vector = table.subarray(id * width, (id + 1) * width);
    const norm = Math.sqrt(vector.reduce((sum, v) => sum + v * v, 0)) || 1;
    rows.set(word, vector.map(v => v / norm));
  });
  return {
    width, rows,
    mean(text) {
      const result = new Float32Array(width);
      let count = 0;
      for (const c of embeddingChars(text)) {
        const vector = rows.get(c);
        if (!vector) continue;
        count++;
        for (let i = 0; i < width; i++) result[i] += vector[i];
      }
      if (count) for (let i = 0; i < width; i++) result[i] /= count;
      return result;
    },
    fold(weights, base) {
      const scores = Float32Array.from(rows, ([char, vector]) =>
        vector.reduce((s, v, i) => s + weights[i] * v, base?.get(char) ?? 0));
      return { chars: [...rows.keys()].join(''), scores: Buffer.from(scores.buffer).toString('base64') };
    }
  };
}
