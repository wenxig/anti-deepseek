import { createInterface } from 'node:readline/promises';
import { Cache, login, type Get } from './api';
import { select, zones, type Groups } from './select';
import { archive, collect } from './comments';

async function session() {
  if (process.env.SESSDATA) return process.env.SESSDATA;
  if (!process.stdin.isTTY) throw Error('请设置 SESSDATA');
  const rl = createInterface({ input: process.stdin, terminal: true });
  process.stderr.write('SESSDATA: ');
  try {
    return (await rl.question('')).trim();
  } finally {
    rl.close();
    process.stderr.write('\n');
  }
}

async function run(cache: Cache, get: Get, groups: Groups) {
  const queued = new Set<number>();
  for (const zone of zones) {
    await select(cache, get, groups, zone);
    const jobs = Object.values(groups[zone])
      .flatMap((u) => u.videos)
      .filter(({ aid }) => {
        if (queued.has(aid) || cache.has('done/' + aid + '.json')) return false;
        queued.add(aid);
        return true;
      });
    let index = 0,
      stopped = false;
    async function worker() {
      while (!stopped && index < jobs.length) {
        const v = jobs[index++];
        console.log(zone, v.bvid, index, '/', jobs.length);
        try {
          await collect(cache, get, v.aid);
        } catch (e) {
          stopped = true;
          throw e;
        }
      }
    }
    const results = await Promise.allSettled([worker(), worker(), worker()]);
    for (const result of results) if (result.status === 'rejected') throw result.reason;
    if (jobs.length && zone !== zones.at(-1)) archive(cache, groups);
  }
}
async function main() {
  const args = process.argv.slice(2);
  if (args.includes('--help')) {
    console.log(
      'collect-bili [--export] [--list-zones] [--help]\n默认读取 SESSDATA，缓存写入 build/bili-sep。--export 仅导出已有缓存。',
    );
    return;
  }
  if (args.includes('--list-zones')) {
    console.log(zones.join('\n'));
    return;
  }
  if (args.some((a) => a !== '--export')) throw Error('未知参数，使用 --help 查看用法');
  if (process.platform !== 'win32') process.umask(0o077);
  const cache = new Cache('build/bili-sep');
  const groups: Groups = cache.has('selected.json') ? cache.read('selected.json') : {};
  try {
    if (!args.includes('--export')) await run(cache, await login(await session()), groups);
  } finally {
    if (!archive(cache, groups)) process.exitCode = 1;
  }
}
main().catch((e) => {
  console.error(e.message);
  process.exitCode = 1;
});
