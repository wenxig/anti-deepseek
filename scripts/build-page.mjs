import fs from 'node:fs';
const extractor = fs.readFileSync('src/detector.mjs', 'utf8').replace(/^export /gm, '');
const weights = fs.readFileSync('model/style.json', 'utf8');
const template = fs.readFileSync('src/page.html', 'utf8');
fs.writeFileSync('detector.html', template.replace('/* DETECTOR */', () => extractor)
  .replace('/* WEIGHTS */', () => weights));
