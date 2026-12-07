import fs from 'node:fs';
import { predict, unpack } from '../src/detector.mjs';

const model = unpack(JSON.parse(fs.readFileSync(new URL('../model/style.json', import.meta.url))));
const text = process.argv.slice(2).join(' ') || fs.readFileSync(0, 'utf8');
console.log(JSON.stringify(predict(text, model)));
