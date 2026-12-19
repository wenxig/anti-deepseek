import { Cache, type Get } from './api';
export const before = Date.parse('2026-09-01T00:00:00+08:00') / 1000;
export const quota = 15;
// 投稿主分区按 tid_v2 1001..1031 排列。专业内容搜索仍使用旧版父、子分区。
const channels = [
  '影视 剪辑',
  '娱乐 明星',
  '音乐 翻唱',
  '舞蹈 宅舞',
  '动画 动漫',
  '绘画 画画',
  '鬼畜 音MAD',
  '游戏 手游',
  '资讯 新闻',
  '知识 科普',
  '人工智能 AI',
  '科技数码 数码',
  '汽车 试驾',
  '时尚美妆 穿搭',
  '家装房产 装修',
  '户外潮流 露营',
  '健身 减脂',
  '体育运动 足球',
  '手工 DIY',
  '美食 做饭',
  '小剧场 短剧',
  '旅游出行 旅行',
  '三农 农村',
  '动物 萌宠',
  '亲子 育儿',
  '健康 医学',
  '情感 恋爱',
  '神秘学 星座',
  'vlog 日常',
  '生活兴趣 兴趣',
  '生活经验 技巧',
];
// https://github.com/pskdje/bilibili-API-collect/blob/main/docs/video/video_zone_v2.md
// 二级分区从 2001 起连续编号，以下为每个主分区的末尾 ID。
const lastChild = [
  2008, 2015, 2027, 2036, 2054, 2058, 2063, 2079, 2083, 2095, 2098, 2105, 2110, 2119, 2123, 2127, 2132,
  2142, 2148, 2153, 2157, 2161, 2166, 2171, 2178, 2184, 2188, 2193, 2197, 2202, 2205,
];
function parentChannel(id: number) {
  if (id < 2001) return id;
  const index = lastChild.findIndex((end) => id <= end);
  return index < 0 ? id : 1001 + index;
}
const legacy: Record<string, number[]> = {
  番剧: [13, 32, 33, 51, 152],
  国创: [167, 153, 168, 169, 170, 195],
  纪录片: [177, 37, 178, 179, 180],
  电影: [23, 145, 146, 147, 83],
  电视剧: [11, 185, 187],
  综艺: [5, 71],
};
const searches = new Map(
  [
    ...channels,
    '番剧 新番 动漫 预告',
    '国创 国漫',
    '纪录片 纪实',
    '电影 院线',
    '电视剧 剧集',
    '综艺 真人秀',
  ].map((words, i) => [
    words.split(' ')[0],
    { words: words.split(' '), rid: i < channels.length ? 1001 + i : 0 },
  ]),
);
export const zones = [
  '鬼畜',
  '美食',
  '番剧',
  ...[...searches.keys()].filter((z) => !['鬼畜', '美食', '番剧'].includes(z)),
];
type Video = { created: number; bvid: string; aid: number };
type Candidate = { mid: string; name: string };
export type Group = Record<string, { name: string; fans: number; videos: Video[] }>;
export type Groups = Record<string, Group>;

export async function* candidates(cache: Cache, get: Get, zone: string) {
  const { words, rid } = searches.get(zone)!;
  const tids = legacy[zone];
  const ended = new Set<string>();
  const checked = new Set<string>();
  for (let page = 1; page <= 50 && ended.size < words.length; page++) {
    for (const keyword of words) {
      if (ended.has(keyword)) continue;
      const data = await cache.load(
        'search/' + zone + '-' + keyword + '-' + page + '.json',
        async () => {
          const d = await get('web-interface/wbi/search/type', {
            search_type: 'video',
            keyword,
            tids: tids?.[0] ?? 0,
            page,
            order: 'click',
          });
          if (!Array.isArray(d.result) && d.numResults !== 0) throw Error('搜索响应异常 ' + zone);
          return {
            last: !d.result?.length || page >= d.numPages,
            items: (d.result ?? []).map((v: any) => ({
              mid: String(v.mid || ''),
              name: v.author,
              aid: v.aid ?? v.id,
              type: Number(v.typeid),
              channel: v.tid_v2 || v.tidv2,
            })),
          };
        },
      );
      if (data.last) ended.add(keyword);
      for (const item of data.items) {
        if (!/^\d+$/.test(item.mid) || checked.has(item.mid)) continue;
        if (tids) {
          if (!tids.includes(item.type) || (zone === '综艺' && item.type !== 71)) continue;
        } else {
          if (!Number.isSafeInteger(Number(item.aid))) throw Error('搜索结果缺少 AV 号');
          const channel =
            item.channel ??
            (await cache.load('channel/' + item.aid + '.json', async () => {
              const view = await get('web-interface/view', { aid: item.aid });
              const id = view.tid_v2 || view.tidv2;
              if (!id) throw Error('视频缺少分区 ' + item.aid);
              return id;
            }));
          if (parentChannel(Number(channel)) !== rid) continue;
        }
        checked.add(item.mid);
        yield item as Candidate;
      }
    }
  }
}

// 与 PiliNaraFuture 的 base64EncodeRandomString 一致，固定截掉两字符，不仅是填充符。
function dmImage(min: number, max: number) {
  const size = min + Math.floor(Math.random() * (max - min + 1));
  const bytes = Array.from({ length: size }, () => 0x26 + Math.floor(Math.random() * 0x59));
  return Buffer.from(bytes).toString('base64').slice(0, -2);
}

export async function spacePage(get: Get, mid: string, pn: number) {
  const d = await get('space/wbi/arc/search', {
    mid,
    pn,
    ps: 30,
    order: 'pubdate',
    tid: 0,
    platform: 'web',
    web_location: '333.1387',
    order_avoided: 'true',
    dm_img_list: '[]',
    dm_img_str: dmImage(16, 64),
    dm_cover_img_str: dmImage(32, 128),
    dm_img_inter: '{"ds":[],"wh":[0,0,0],"of":[0,0,0]}',
  });
  if (!Array.isArray(d?.list?.vlist) || (d.page?.pn != null && Number(d.page.pn) !== pn)) {
    throw Error('投稿列表结构或页码异常 ' + mid + ' 页 ' + pn);
  }
  return d;
}

export async function videos(cache: Cache, get: Get, mid: string) {
  const file = (pn: number) => 'space/' + mid + '-' + pn + '.json';
  let last = 1000;
  const page = (pn: number) =>
    cache.load<Video[]>(file(pn), async () => {
      const d = await spacePage(get, mid, pn);
      if (Number.isSafeInteger(d.page?.count)) last = Math.min(last, Math.ceil(d.page.count / 30));
      if (!d.list.vlist.length && d.page.count > (pn - 1) * 30) throw Error('投稿列表异常 ' + mid);
      return d.list.vlist.map(({ created, bvid, aid }: Video) => ({ created, bvid, aid }));
    });
  // 投稿按时间降序。先复用连续缓存，再倍增探测，二分找到第一张含截止日前投稿的页。
  const eligible = (v: Video) => v.created < before;
  let low = 0;
  while (low < last && cache.has(file(low + 1))) {
    const rows = await page(low + 1);
    if (rows.some(eligible)) break;
    if (rows.length < 30) return [];
    low++;
  }
  let high = low + 1;
  if (!cache.has(file(high)) && low) high = Math.min(last, low * 2);
  while (high <= last) {
    const rows = await page(high);
    if (rows.some(eligible) || rows.length < 30 || high >= last) break;
    low = high;
    high = Math.min(last, high * 2);
  }
  high = Math.min(high, last + 1);
  while (low + 1 < high) {
    const midPage = Math.floor((low + high) / 2);
    const rows = await page(midPage);
    if (rows.some(eligible) || rows.length < 30) high = midPage;
    else low = midPage;
  }
  const found = new Map<number, Video>();
  for (let pn = high; pn <= last; pn++) {
    const rows = await page(pn);
    for (const v of rows) if (eligible(v)) found.set(v.aid, v);
    if (found.size >= quota || rows.length < 30) break;
  }
  return [...found.values()].sort((a, b) => b.created - a.created).slice(0, quota);
}
const levels = [2000000, 1000000, 500000, 200000];
export async function select(
  cache: Cache,
  get: Get,
  groups: Groups,
  zone: string,
  pool = candidates(cache, get, zone),
) {
  const group = (groups[zone] ??= {});
  const used = new Set(
    Object.entries(groups)
      .filter(([z]) => z !== zone)
      .flatMap(([, g]) => Object.keys(g)),
  );
  const state = 'selection/' + zone + '.json';
  if (Object.keys(group).length >= quota || cache.has(state)) return;
  const seen = new Set<string>();
  const pending = new Map<string, { name: string; fans: number }>();
  // 断点续跑时按缓存顺序重放，已入选本区的 UID 仍占探索名额。
  let fresh = 0;
  for (const floor of levels) {
    const accept = async () => {
      for (const [mid, u] of pending) {
        if (u.fans < floor) continue;
        pending.delete(mid);
        const items = await videos(cache, get, mid);
        if (items.length !== quota) continue;
        group[mid] = { ...u, videos: items };
        cache.write('selected.json', JSON.stringify(groups));
        console.log(zone, u.name, u.fans, Object.keys(group).length);
        if (Object.keys(group).length === quota) return true;
      }
      return false;
    };
    if (await accept()) return;
    let count = 0;
    while (count < 30) {
      const result = await pool.next();
      if (result.done) break;
      const { mid, name } = result.value;
      if (used.has(mid) || seen.has(mid)) continue;
      seen.add(mid);
      count++;
      if (group[mid]) continue;
      const fans = await cache.load<number>('fans/' + mid + '.json', async () => {
        fresh++;
        const { follower } = await get('relation/stat', { vmid: mid });
        if (!Number.isSafeInteger(follower)) throw Error('粉丝数异常 ' + mid);
        return follower;
      });
      pending.set(mid, { name, fans });
      if (await accept()) return;
    }
    if (fresh)
      console.log(
        zone,
        '门槛',
        floor,
        '累计探索',
        seen.size,
        '新增粉丝查询',
        fresh,
        '已选',
        Object.keys(group).length,
      );
    fresh = 0;
  }
  cache.write('selected.json', JSON.stringify(groups));
  cache.write(state, JSON.stringify({ checked: seen.size, selected: Object.keys(group) }));
}
