import fs from 'node:fs';

export function readPersonaData() {
  const files = { xiaojingyu: 'datasets/text/corpus/persona.jsonl', deepsleep: 'datasets/text/corpus/deepsleep.jsonl',
    proplus: 'datasets/text/corpus/proplus.jsonl', roast: 'datasets/text/corpus/roast.jsonl', sunba: 'datasets/text/corpus/sunba.jsonl' };
  const sceneSplits = new Map();
  return Object.entries(files).flatMap(([persona, file]) =>
    fs.readFileSync(file, 'utf8').trim().split('\n').map(line => {
      const row = JSON.parse(line);
      const previous = sceneSplits.get(row.scene);
      if (!['dev', 'test'].includes(row.split) || (previous && previous !== row.split)) {
        throw new Error('同一场景必须使用同一数据分区');
      }
      sceneSplits.set(row.scene, row.split);
      return { ...row, persona };
    })
  );
}
