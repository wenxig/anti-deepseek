import fs from 'node:fs';
import { predict, unpack } from './training-features.mjs';

import { readPersonaData } from './persona-data.mjs';

const all = readPersonaData();
const holdout = all.filter(r => r.split === 'test');
const development = all.filter(r => r.split === 'dev');
const developmentText = new Set(development.flatMap(r => [r.control, ...r.bubbles]));

for (const file of ['datasets/text/corpus/expanded/persona.jsonl', 'datasets/text/corpus/expanded/proplus.jsonl']) {
  for (const line of fs.readFileSync(file, 'utf8').trim().split('\n')) {
    const r = JSON.parse(line);
    for (const text of [...r.bubbles, r.control]) developmentText.add(text);
  }
}

function evaluate(rows, model, include = () => true) {
  let tp = 0, tn = 0, fp = 0, fn = 0;
  const controls = new Set();
  for (const row of rows) {
    for (const text of row.bubbles.filter(include)) {
      if (predict(text, model).likeDeepSeek) tp++;
      else fn++;
    }
    const id = JSON.stringify([row.scene, row.control]);
    if (!controls.has(id) && include(row.control)) {
      controls.add(id);
      if (predict(row.control, model).likeDeepSeek) fp++;
      else tn++;
    }
  }
  return { tp, fn, tn, fp, accuracy: (tp + tn) / (tp + tn + fp + fn),
    recall: tp / (tp + fn), specificity: tn / (tn + fp) };
}

const controlAudit = fs.readFileSync('datasets/text/corpus/chat-controls.jsonl', 'utf8').trim().split('\n')
  .map(line => JSON.parse(line)).filter(r => r.split === 'audit');
const auditRows = ['persona', 'deepsleep', 'proplus', 'roast', 'sunba'].flatMap(name =>
  fs.readFileSync('datasets/text/corpus/audit/' + name + '.jsonl', 'utf8').trim().split('\n').map(line => JSON.parse(line)));
const allowedScenes = new Set(controlAudit.map(r => r.question));
const usedScenes = new Set(all.map(r => r.scene));
if (auditRows.some(r => !allowedScenes.has(r.scene) || usedScenes.has(r.scene))) {
  throw new Error('复核对话与原始数据划分不符');
}

const report = { scenarios: new Set(all.map(r => r.scene)).size, testScenes: new Set(holdout.map(r => r.scene)).size,
  testPersonaRunsWithoutText: holdout.filter(r => !r.bubbles.length).length, results: {} };
for (const [name, file] of Object.entries({
  xiaojingyuOnly: 'training/text/results/xiaojingyu/style.json',
  twoPersonas: 'training/text/results/two-personas/style.json',
  joint: 'inference/text/style.json'
})) {
  const model = unpack(JSON.parse(fs.readFileSync(file, 'utf8')));
  const auditFP = controlAudit.filter(r => predict(r.text, model).likeDeepSeek).length;
  report.results[name] = { freshMatched: evaluate(auditRows, model),
    freshByPersona: Object.fromEntries([...new Set(auditRows.map(r => r.persona))].map(persona =>
      [persona, evaluate(auditRows.filter(r => r.persona === persona), model)])),
    humanAudit: { count: controlAudit.length, falsePositives: auditFP },
    overall: evaluate(holdout, model),
    byPersona: Object.fromEntries([...new Set(holdout.map(r => r.persona))].map(persona =>
      [persona, evaluate(holdout.filter(r => r.persona === persona), model)])),
    byControlSource: Object.fromEntries([...new Set(holdout.map(r => r.source))].map(source =>
      [source, evaluate(holdout.filter(r => r.source === source), model)])),
    unseenText: evaluate(holdout, model, text => !developmentText.has(text)) };
}
fs.writeFileSync('training/text/results/persona-test.json', JSON.stringify(report, null, 2) + '\n');
console.log(JSON.stringify(report, null, 2));
