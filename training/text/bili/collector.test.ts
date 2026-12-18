import { test, expect, beforeEach, afterEach } from 'bun:test';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { unzipSync, strFromU8 } from 'fflate';
import { Cache, parse, type Get } from './api';
import { zones, select, candidates, before, type Groups } from './select';
import { collect, archive, until } from './comments';

let cache: Cache;
beforeEach(() => {
  cache = new Cache(mkdtempSync(join(tmpdir(), 'bili-test-')));
});
afterEach(() => rmSync(cache.base, { recursive: true, force: true }));
const offline: Get = async () => {
  throw Error('unexpected request');
};
async function* pool(start = 1, end = 150) {
  for (let i = start; i <= end; i++) {
    yield { mid: String(i), name: '作者' };
    yield { mid: String(i), name: '作者' };
  }
}
function uploads(mid: number) {
  return Array.from({ length: 16 }, (_, i) => ({
    aid: mid * 16 + i,
    bvid: 'BV' + (mid * 16 + i),
    created: before - i,
  }));
}

test('每区独立降档，回看旧候选，边界达标，120 人截止，续跑不再追加', async () => {
  const groups: Groups = {};
  const calls: number[] = [];
  const get: Get = async (endpoint, p) => {
    if (endpoint === 'relation/stat') {
      calls.push(+p.vmid);
      return {
        follower:
          (
            { 1: 2000000, 2: 1000000, 31: 500000, 61: 200000, 120: 200000, 121: 3000000 } as Record<
              number,
              number
            >
          )[+p.vmid] ?? 199999,
      };
    }
    return { list: { vlist: uploads(+p.mid) } };
  };
  await select(cache, get, groups, '动画', pool());
  expect(calls).toHaveLength(120);
  expect(Object.keys(groups.动画)).toEqual(['1', '2', '31', '61', '120']);
  expect(groups.动画['1'].videos.map((v) => v.aid)).toEqual(
    uploads(1)
      .slice(1)
      .map((v) => v.aid),
  );
  await select(cache, offline, groups, '动画', pool());
  await select(cache, get, groups, '游戏', pool(121, 121));
  expect(groups.游戏['121'].fans).toBe(3000000);
});

test('第 30 位后降档，满 15 位立即停止，跨区排重', async () => {
  const groups: Groups = { 美食: { '1': { name: '甲', fans: 2000000, videos: uploads(1).slice(1) } } };
  let count = 0;
  const get: Get = async (endpoint, p) => {
    if (endpoint === 'relation/stat') {
      count++;
      return { follower: 1000000 };
    }
    expect(count).toBe(30);
    return { list: { vlist: uploads(+p.mid) } };
  };
  await select(cache, get, groups, '鬼畜', pool());
  expect(count).toBe(30);
  expect(Object.keys(groups.鬼畜)).toHaveLength(15);
  expect(groups.鬼畜['1']).toBeUndefined();
});

test('全分区，搜索结果按真实分区过滤', async () => {
  expect(new Set(zones).size).toBe(37);
  const get: Get = async (endpoint, p) =>
    endpoint.endsWith('view')
      ? { tid_v2: 2037 }
      : {
          result: [
            { mid: 1, aid: 2, author: '甲' },
            { mid: 2, aid: 3, tid_v2: 1001 },
          ],
          numPages: 1,
        };
  expect(await Array.fromAsync(candidates(cache, get, '动画'))).toEqual([
    expect.objectContaining({ mid: '1' }),
  ]);
  expect(parse('{"rpid":1234567890123456789}').rpid).toBe('1234567890123456789');
});

function reply(rpid: number, ctime = 0, rcount = 0) {
  return {
    rpid,
    ctime,
    rcount,
    member: { uname: '甲' },
    content: { message: ' 回复 @甲 :回复＠乙： 正文 @丙 :你好' },
  };
}
test('热评三页，数字游标、子评论、时间边界及缓存', async () => {
  const offsets: number[] = [];
  const get: Get = async (endpoint, p) => {
    if (endpoint.endsWith('/reply')) {
      expect(p.root).toBe(1);
      return { page: { num: 1 }, replies: [reply(20), reply(21, until)] };
    }
    offsets.push(+p.next);
    return {
      cursor: { mode: 3, is_end: false, next: offsets.length + 1 },
      replies: [reply(1, 0, 7), reply(offsets.length + 1), reply(10, until)],
    };
  };
  const result = await collect(cache, get, 1);
  expect(offsets).toEqual([0, 2, 3]);
  expect(result).toEqual({
    pages: 3,
    roots: 4,
    rows: Array(5).fill({ username: '甲', content: '正文 @丙 :你好' }),
  });
  expect(await collect(cache, offline, 1)).toEqual(result);
});

test('拒绝重复页，不写完成标记', async () => {
  await expect(
    collect(
      cache,
      async (_, p) => ({ cursor: { mode: 3, next: +p.next + 1, is_end: false }, replies: [reply(1)] }),
      1,
    ),
  ).rejects.toThrow('重复页');
  expect(cache.has('done/1.json')).toBeFalse();
});
test('不足额结束也能完整导出，共用视频只计一次，核对表与 JSON 一致', async () => {
  const groups: Groups = {};
  for (const zone of ['鬼畜', '美食']) {
    const i = zone === '鬼畜' ? 1 : 2;
    await select(
      cache,
      async (_, p) => (p.vmid ? { follower: 200000 } : { list: { vlist: uploads(i) } }),
      groups,
      zone,
      pool(i, i),
    );
  }
  groups.美食['2'].videos[0] = groups.鬼畜['1'].videos[0];
  for (const g of Object.values(groups))
    for (const u of Object.values(g))
      for (const v of u.videos) {
        await collect(
          cache,
          async () => ({
            cursor: { mode: 3, is_end: true },
            replies: [{ ...reply(1, 0, 2), replies: [reply(2), reply(3, until)] }],
          }),
          v.aid,
        );
      }
  expect(archive(cache, groups)).toBeFalse();
  expect(archive(cache, groups, ['鬼畜', '美食'])).toBeTrue();
  const zip = unzipSync(await Bun.file(join(cache.base, 'comments.zip')).bytes());
  expect(JSON.parse(strFromU8(zip['美食区.json']))).toHaveLength(28);
  expect(strFromU8(zip['核对表.tsv'])).toContain('共用，已计入 UID 1');
});

test('中断后从缓存重放，不重复请求粉丝数，不重置降档计数', async () => {
  const groups: Groups = {};
  let fail = true;
  let requests = 0;
  const get: Get = async (endpoint, p) => {
    if (endpoint === 'relation/stat') {
      if (fail && p.vmid === '18') throw Error('暂停');
      requests++;
      return { follower: p.vmid === '1' ? 2000000 : 1000000 };
    }
    return { list: { vlist: uploads(+p.mid) } };
  };
  await expect(select(cache, get, groups, '音乐', pool())).rejects.toThrow('暂停');
  fail = false;
  const resumed = cache.read('selected.json');
  await select(cache, get, resumed, '音乐', pool());
  expect(requests).toBe(30);
  expect(Object.keys(resumed.音乐)).toHaveLength(15);
});
