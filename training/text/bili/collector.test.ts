import { test, expect, beforeEach, afterEach } from 'bun:test';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { unzipSync, strFromU8 } from 'fflate';
import {
  Cache,
  parse,
  WbiKeys,
  mixinKey,
  signedQuery,
  responseIssue,
  SearchPace,
  serializeSearch,
  type Get,
} from './api';
import { zones, select, spacePage, videos, candidates, before, type Groups } from './select';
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

test('视频搜索与投稿搜索跨客户端串行，失败后继续，评论不受阻塞', async () => {
  const started: string[] = [];
  let release!: () => void;
  const gate = new Promise<void>((resolve) => {
    release = resolve;
  });
  const request: Get = async (_, { id }) => {
    started.push(String(id));
    if (id === '视频') {
      await gate;
      throw Error('搜索失败');
    }
    return id;
  };
  const first = serializeSearch(request);
  const second = serializeSearch(request);
  const video = first('web-interface/wbi/search/type', { id: '视频' });
  await Promise.resolve();
  const space = second('space/wbi/arc/search', { id: '投稿' });
  const next = first('web-interface/wbi/search/type', { id: '下一页' });
  await first('v2/reply/wbi/main', { id: '评论' });
  expect(started).toEqual(['视频', '评论']);
  release();
  await expect(video).rejects.toThrow('搜索失败');
  expect(await Promise.all([space, next])).toEqual(['投稿', '下一页']);
  expect(started).toEqual(['视频', '评论', '投稿', '下一页']);
});

test('搜索间隔和服务端冷却跨重启保留，短间隔不会缩短已有冷却', () => {
  const pace = new SearchPace(cache);
  pace.reserve(1000);
  expect(new SearchPace(cache).remaining(7000)).toBe(24000);
  pace.reserve(2000, 120000);
  pace.reserve(3000);
  expect(new SearchPace(cache).remaining(8000)).toBe(114000);
  expect(new SearchPace(cache).remaining(122000)).toBe(0);
});

test('高频投稿从第 23 页缓存跳到日期边界，跨页结果与逐页相同', async () => {
  const all = Array.from({ length: 1500 }, (_, aid) => ({
    aid,
    bvid: 'BV' + aid,
    created: before + 1103 - aid,
  }));
  const rows = (pn: number) => all.slice((pn - 1) * 30, pn * 30);
  for (let pn = 1; pn <= 23; pn++) cache.write('space/1-' + pn + '.json', JSON.stringify(rows(pn)));
  const pages: number[] = [];
  const result = await videos(
    cache,
    async (_, p) => {
      pages.push(+p.pn);
      return { list: { vlist: rows(+p.pn) }, page: { count: all.length } };
    },
    '1',
  );
  expect(pages.length).toBeLessThan(9);
  expect(result).toEqual(all.slice(1104, 1119));
  expect(await videos(cache, offline, '1')).toEqual(result);
});

test('跳过末页后回查不足一页的投稿，缓存仍可复用', async () => {
  const all = Array.from({ length: 97 }, (_, aid) => ({
    aid,
    bvid: 'BV' + aid,
    created: before + 91 - aid,
  }));
  for (let pn = 1; pn <= 3; pn++)
    cache.write('space/1-' + pn + '.json', JSON.stringify(all.slice((pn - 1) * 30, pn * 30)));
  const get: Get = async (_, p) => ({
    list: { vlist: all.slice((+p.pn - 1) * 30, +p.pn * 30) },
    page: { count: all.length },
  });
  expect(await videos(cache, get, '1')).toEqual(all.slice(92));
  expect(await videos(cache, offline, '1')).toEqual(all.slice(92));
});

test('第 46 页连续两次 412 后，换到第 34、40 页仍沿用降速状态', () => {
  const pace = new SearchPace(cache);
  const start = Date.parse('2026-12-19T00:54:32.208Z');
  pace.reserve(start);
  expect(pace.limited(start, 0)).toBe(60_000);
  expect(pace.limited(start + 60_000, 0)).toBe(120_000);
  const page46 = start + 180_000;
  pace.succeeded(page46);
  const resumed = new SearchPace(cache);
  expect(resumed.remaining(page46 + 30_000)).toBe(90_000);
  const page34 = page46 + 120_000;
  expect(resumed.limited(page34, 0)).toBe(240_000);
  resumed.succeeded(page34 + 240_000);
  expect(new SearchPace(cache).remaining(page34 + 270_000)).toBe(210_000);
});

test('每五次成功逐级恢复，尊重超过上限的 Retry-After，兼容旧截止时间', () => {
  let now = Date.now();
  cache.write('search-pace.json', String(now + 120000));
  const pace = new SearchPace(cache);
  expect(pace.remaining(now)).toBe(120000);
  now += 120000;
  expect(pace.limited(now, 3600000)).toBe(3600000);
  now += 3600000;
  expect(pace.limited(now, 0)).toBe(120_000);
  now += 120_000;
  expect(pace.limited(now, 0)).toBe(240_000);
  now += 240_000;
  for (const delay of [120_000, 60_000, 30_000]) {
    for (let n = 1; n <= 5; n++) {
      const current = new SearchPace(cache);
      current.succeeded(now);
      const wait = current.remaining(now);
      if (n === 5) expect(wait).toBe(delay);
      else expect(wait).toBeGreaterThan(delay);
      now += wait;
    }
  }
});

test('BACNext Wbi 签名覆盖真实投稿参数，空值省略，0 保留，特殊字符按规范编码', async () => {
  const url = 'https://example.com/' + '0123456789abcdef'.repeat(2) + '.png';
  const key = mixinKey({ wbi_img: { img_url: url, sub_url: url } });
  await spacePage(
    async (endpoint, params) => {
      expect(endpoint).toBe('space/wbi/arc/search');
      expect(params.keyword).toBeUndefined();
      const { dm_img_list, dm_img_inter, dm_img_str, dm_cover_img_str, ...base } = params;
      expect(dm_img_list).toBe('[]');
      expect(dm_img_inter).toBe('{"ds":[],"wh":[0,0,0],"of":[0,0,0]}');
      expect(dm_img_str).toMatch(/^[a-zA-Z0-9+/]{22,86}$/);
      expect(dm_cover_img_str).toMatch(/^[a-zA-Z0-9+/]{42,170}$/);
      const full = new URLSearchParams(signedQuery(params, key, 1700000000000));
      for (const field of ['dm_img_list', 'dm_img_inter', 'dm_img_str', 'dm_cover_img_str']) {
        expect(full.get(field)).toBe(String(params[field]));
        const changed = signedQuery({ ...params, [field]: 'changed' }, key, 1700000000000);
        expect(new URLSearchParams(changed).get('w_rid')).not.toBe(full.get('w_rid'));
      }
      const actual = signedQuery({ ...base, keyword: '' }, key, 1700000000000);
      expect(actual).toBe(
        'mid=652239032&order=pubdate&order_avoided=true&platform=web&pn=40&ps=30&tid=0&web_location=333.1387&wts=1700000000&w_rid=baa56644eec962eb7316c08a1211e093',
      );
      return { list: { vlist: [] }, page: { pn: 40, count: 0 } };
    },
    '652239032',
    40,
  );
  expect(signedQuery({ page: 1, keyword: "a b~中文!'()*" }, key, 1700000000000)).toBe(
    'keyword=a%20b~%E4%B8%AD%E6%96%87&page=1&wts=1700000000&w_rid=169742f2c7b970e9ec160765ff9be2b3',
  );
});

test('WBI 密钥过期后并发任务共用一次刷新，刷新失败后可以恢复', async () => {
  let now = 0,
    calls = 0;
  const keys = new WbiKeys(
    async () => {
      calls++;
      if (calls === 3) throw Error('刷新失败');
      return String(calls);
    },
    () => now,
  );
  expect(await keys.current()).toBe('1');
  now = 599999;
  expect(await keys.current()).toBe('1');
  now++;
  expect(await Promise.all([keys.current(), keys.current(), keys.current()])).toEqual(['2', '2', '2']);
  now += 600000;
  await expect(keys.current()).rejects.toThrow('刷新失败');
  expect(await keys.current()).toBe('4');
});

test('拦截响应、接口错误码和验证提示分开处理，不打印响应中的凭据', () => {
  expect(responseIssue(412, '<html>blocked</html>', undefined)?.message).toContain('HTML');
  expect(responseIssue(200, '', { code: -412 })?.message).toContain('HTTP 200 API -412');
  expect(responseIssue(412, '<html>risk-captcha</html>', undefined)?.retry).toBeFalse();
  const issue = responseIssue(200, '', { code: 0, data: { v_voucher: 'sensitive' } });
  expect(issue?.message).toContain('验证');
  expect(issue?.message).not.toContain('sensitive');
  expect(responseIssue(200, '', { code: -101 })?.message).toContain('登录失效');
  expect(responseIssue(200, '', { code: 0, data: { is_risk: false } })).toBeUndefined();
});
