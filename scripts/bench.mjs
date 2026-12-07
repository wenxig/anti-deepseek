import fs from 'node:fs';
import { readPersonaData } from './persona-data.mjs';
import { performance } from 'node:perf_hooks';
import { predict, unpack } from '../src/detector.mjs';

const model = unpack(JSON.parse(fs.readFileSync('model/style.json', 'utf8')));
const texts = readPersonaData().filter(r => r.split === 'test').flatMap(r => [...r.bubbles, r.control]);
for (const text of texts) predict(text, model);
const times = [];
for (let i = 0; i < 5000; i++) {
  const text = texts[i % texts.length];
  const start = performance.now();
  predict(text, model);
  times.push(performance.now() - start);
}
times.sort((a, b) => a - b);
console.log({ runs: times.length, p50_ms: times[2500], p95_ms: times[4750] });
