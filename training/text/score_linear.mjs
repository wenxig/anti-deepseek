// Score a JSONL split in order for calibrating and evaluating the review stage.
import fs from 'node:fs';
import { predict, unpack } from './training-features.mjs';

const [, , file, split] = process.argv;
const model = unpack(JSON.parse(fs.readFileSync(file, 'utf8')));
const results = fs.readFileSync(split, 'utf8').trimEnd().split('\n')
  .map(line => predict(JSON.parse(line).text, model));
console.log(JSON.stringify({ threshold: model.threshold, shortThreshold: model.shortThreshold,
  scores: results.map(r => r.score), thresholds: results.map(r => r.threshold) }));
