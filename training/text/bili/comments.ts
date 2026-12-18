import { zipSync, strToU8 } from 'fflate';
import { Cache, type Get } from './api';
import { before, quota, zones, type Groups } from './select';
export const until = Date.parse('2026-10-02T00:00:00+08:00') / 1000;
type Row = { username: string; content: string };
type Reply = [string | number, number, string, string];
type Thread = [Reply, number, Reply[]];
type Hot = [boolean, number, Thread[], (number | string)[]];
function clean(text: string) {
  return text.replace(/^(?:\s*回复[ \t　]*[@＠][^\s:：]+[ \t　]*[:：]\s*)+/u, '');
}
function compact(r: any): Reply {
  return [r.rpid_str ?? r.rpid, r.ctime, r.member.uname, clean(r.content.message)];
}
function done(cache: Cache, file: string) {
  const d = cache.read(file) as { pages: number; roots: number; rows: Row[] };
  for (const row of d.rows) row.content = clean(row.content);
  return d;
}
export async function collect(cache: Cache, get: Get, aid: number) {
  const file = 'done/' + aid + '.json';
  if (cache.has(file)) return done(cache, file);
  const roots = new Map<string, Thread>(),
    seen = new Set<string>();
  let offset = 0,
    pages = 0;
  while (pages < 3) {
    pages++;
    const [end, next, batch, ids]: Hot = await cache.load<Hot>(
      'hot/' + aid + '-' + pages + '.json',
      async () => {
        const d = await get('v2/reply/wbi/main', { type: 1, oid: aid, mode: 3, next: offset });
        const c = d.cursor,
          rows = d.replies ?? [];
        if (c.mode !== 3 || (!rows.length && !c.is_end)) throw Error('热评响应异常 ' + aid);
        if (!c.is_end && pages < 3 && (!Number.isInteger(c.next) || c.next <= offset))
          throw Error('热评游标异常 ' + aid);
        const ids = rows.map((r: any) => r.rpid_str ?? r.rpid);
        if (ids.length && ids.every((id: number | string) => seen.has(String(id))))
          throw Error('热评重复页 ' + aid);
        return [
          c.is_end,
          c.next,
          rows
            .filter((r: any) => r.ctime < until)
            .map((r: any) => [compact(r), r.rcount, (r.replies ?? []).map(compact)]),
          ids,
        ];
      },
    );
    offset = next;
    for (const id of ids) seen.add(String(id));
    for (const t of batch) if (!roots.has(String(t[0][0]))) roots.set(String(t[0][0]), t);
    if (end) break;
  }
  const rows: Row[] = [],
    emitted = new Set<string>();
  for (const [root, count, inline] of roots.values()) {
    const children =
      count <= inline.length
        ? inline
        : await cache.load<Reply[]>('sub/' + aid + '-' + root[0] + '.json', async () => {
            const d = await get('v2/reply/reply', { type: 1, oid: aid, root: root[0], pn: 1, ps: 20 });
            if (d.page.num !== 1) throw Error('子评论页码异常 ' + aid);
            return (d.replies ?? []).map(compact);
          });
    for (const [id, time, username, text] of [root, ...children.slice(0, 20)]) {
      if (time >= until || emitted.has(String(id))) continue;
      emitted.add(String(id));
      rows.push({ username, content: clean(text) });
    }
  }
  const result = { pages, roots: roots.size, rows };
  cache.write(file, JSON.stringify(result));
  return result;
}
function cell(v: unknown) {
  const s = String(v);
  return /["\t\r\n]/.test(s) ? '"' + s.replaceAll('"', '""') + '"' : s;
}
export function archive(cache: Cache, groups: Groups, scope = zones) {
  const audit = [
    '分区\tUP主\tUID\t采集时粉丝数\t状态\tBV号\t已取热评页\t缺失子评论页\t主评论数\t子评论数',
  ];
  const files: Record<string, Uint8Array> = {};
  const finished = new Map<string, { aid: number; owner: string }>(),
    authors = new Set<string>();
  let complete = true;
  // Preserve historical shared-video ownership when reading Python snapshots.
  for (const zone of ['番剧', ...scope.filter((z) => z !== '番剧')].filter((z) => scope.includes(z))) {
    const group = groups[zone] ?? {};
    if (Object.keys(group).length < quota && !cache.has('selection/' + zone + '.json')) complete = false;
    const rows: Row[] = [];
    for (const [mid, u] of Object.entries(group)) {
      if (
        authors.has(mid) ||
        !(u.fans >= 200000) ||
        u.videos.length !== quota ||
        new Set(u.videos.map((v) => v.bvid)).size !== quota
      )
        throw Error('名单异常 ' + mid);
      authors.add(mid);
      for (const v of u.videos) {
        if (!(v.created < before)) throw Error('视频异常 ' + v.bvid);
        const file = 'done/' + v.aid + '.json';
        if (!cache.has(file)) {
          complete = false;
          continue;
        }
        const prefix = [zone, u.name, mid, u.fans];
        const shared = finished.get(v.bvid);
        if (shared) {
          if (shared.aid !== v.aid) throw Error('BV 与 AV 不一致 ' + v.bvid);
          audit.push(
            [...prefix, '共用，已计入 UID ' + shared.owner, v.bvid, '', 0, 0, 0].map(cell).join('\t'),
          );
          continue;
        }
        const d = done(cache, file);
        finished.set(v.bvid, { aid: v.aid, owner: mid });
        rows.push(...d.rows);
        audit.push(
          [
            ...prefix,
            '完整',
            v.bvid,
            Array.from({ length: d.pages }, (_, i) => i + 1).join(','),
            0,
            d.roots,
            d.rows.length - d.roots,
          ]
            .map(cell)
            .join('\t'),
        );
      }
    }
    files[zone + '区.json'] = strToU8(JSON.stringify(rows));
  }
  if (!finished.size) return false;
  files['核对表.tsv'] = strToU8('\ufeff' + audit.join('\r\n') + '\r\n');
  const name = complete ? 'comments.zip' : 'partial.zip';
  cache.write(name, zipSync(files, { level: 3 }));
  console.log(name, '去重后视频数', finished.size);
  return complete;
}
