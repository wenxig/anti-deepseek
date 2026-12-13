// Score a JSONL split in order for calibrating and evaluating the review stage.
import fs from 'node:fs';
import { predict, unpack } from './training-features.mjs';

const [, , file, split] = process.argv;
const model = unpack(JSON.parse(fs.readFileSync(file, 'utf8')));
const scores = fs.readFileSync(split, 'utf8').trimEnd().split('\n')
  .map(line => predict(JSON.parse(line).text, model).score);
console.log(JSON.stringify({ threshold: model.threshold, scores }));
