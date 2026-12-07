import fs from 'node:fs';

export function readPersonaData() {
  const files = { xiaojingyu: 'data/persona.jsonl', deepsleep: 'data/deepsleep.jsonl',
    proplus: 'data/proplus.jsonl', roast: 'data/roast.jsonl', sunba: 'data/sunba.jsonl' };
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
