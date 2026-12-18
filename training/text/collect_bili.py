"""Python 3.10+. Run from repo root. Reads SESSDATA or prompts without echo."""
import csv
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from threading import Lock
from datetime import datetime, timezone, timedelta
import getpass
import hashlib
import io
import json
import os
from pathlib import Path
import random
import sys
import email.utils
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
import zipfile

from comment_text import strip_reply_prefix

BASE = Path('build/bili-sep')
TZ = timezone(timedelta(hours=8))
BEFORE = datetime(2026, 9, 1, tzinfo=TZ).timestamp()
UNTIL = datetime(2026, 10, 2, tzinfo=TZ).timestamp()
ZONES = {
    '番剧': ((13, 32, 33, 51, 152), '番剧 新番 动漫 动画 剧场版 预告 日本 声优 PV 动漫杂谈'),
    '鬼畜': ((119, 22, 26, 126, 127, 216), '鬼畜 音MAD 人力VOCALOID 鬼畜剧场'),
    '美食': ((211, 76, 212, 213, 214, 215), '美食 做饭 探店 料理'),
}


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding='utf8')
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


class Client:
    def __init__(self, token):
        if not token or any(c in token for c in '\r\n;'):
            raise ValueError('无效的 SESSDATA')
        self.headers = {'Cookie': 'SESSDATA=' + token, 'Referer': 'https://www.bilibili.com/',
                        'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36'}
        self.next_start = 0
        self.pause_until = 0
        self.pause_lock = Lock()
        nav = self.get('web-interface/nav')
        if not nav['isLogin']:
            raise RuntimeError('登录失效')
        s = ''.join(Path(nav['wbi_img'][k]).stem for k in ('img_url', 'sub_url'))
        self.key = ''.join(s[i] for i in [46,47,18,2,53,8,23,32,15,50,10,31,58,3,45,35,
                                          27,43,5,49,33,9,42,19,29,28,14,39,12,38,41,13])

    def get(self, endpoint, **params):
        for attempt in range(5):
            try:
                return self.request(endpoint, **params)
            except HTTPError as exc:
                if attempt == 4 or (exc.code not in (412, 429) and exc.code < 500):
                    raise
                retry = exc.headers.get('Retry-After', '0')
                if retry.isdigit():
                    seconds = int(retry)
                else:
                    seconds = email.utils.parsedate_to_datetime(retry).timestamp() - time.time()
                delay = max(seconds, 120 * 2**attempt)
                if exc.code in (412, 429):
                    with self.pause_lock:
                        self.pause_until = max(self.pause_until, time.monotonic() + delay)
                print(endpoint, exc.code, '暂停秒数', delay, flush=True)
            except (URLError, TimeoutError, ConnectionError):
                if attempt == 4:
                    raise
                delay = 15 * 2**attempt
            time.sleep(delay)

    def wait_for_slot(self):
        time.sleep(random.uniform(3, 4))
        while True:
            with self.pause_lock:
                now = time.monotonic()
                remaining = max(self.pause_until, self.next_start) - now
                if remaining <= 0:
                    self.next_start = now + 1.0
                    return
            time.sleep(remaining)

    def request(self, endpoint, **params):
        self.wait_for_slot()
        if '/wbi/' in endpoint:
            params['wts'] = int(time.time())
            q = urlencode(sorted(params.items()))
            params['w_rid'] = hashlib.md5((q + self.key).encode()).hexdigest()
        req = Request('https://api.bilibili.com/x/' + endpoint + '?' + urlencode(sorted(params.items())))
        headers = self.headers.copy()
        if endpoint.startswith('space/'):
            headers.update(Origin='https://space.bilibili.com', Referer=f"https://space.bilibili.com/{params['mid']}/upload/video")
        for k, v in headers.items():
            req.add_unredirected_header(k, v)
        with urlopen(req, timeout=30) as res:
            obj = json.load(res)
        if obj['code']:
            raise RuntimeError(endpoint, obj['code'], obj.get('message'))
        return obj['data']


def videos(api, mid):
    found = {}
    for pn in range(1, 1001):
        path = BASE / 'space' / f'{mid}-{pn}.json'
        if not path.exists():
            d = api.get('space/wbi/arc/search', mid=mid, pn=pn, ps=30, order='pubdate', tid=0, platform='web',
                        keyword='', web_location='333.1387', order_avoided='true')
            rows = [{k: v[k] for k in ('created', 'bvid', 'aid')} for v in d['list']['vlist']]
            if not rows and d['page']['count'] > (pn-1)*30:
                raise RuntimeError('投稿列表异常', mid, pn)
            save(path, rows)
        rows = read(path)
        found.update((v['aid'], v) for v in rows if v['created'] < BEFORE)
        if len(found) >= 15 or len(rows) < 30:
            return sorted(found.values(), key=lambda v: -v['created'])[:15]
    raise RuntimeError('投稿翻页超出范围', mid)


def candidates(api, zone):
    tids, words = ZONES[zone]
    for page in range(1, 51):
        for word in words.split():
            path = BASE / 'pool' / f'{zone}-{word}-{page}.json'
            if not path.exists():
                d = api.get('web-interface/wbi/search/type', search_type='video', keyword=word,
                            tids=tids[0], page=page, order='click')
                rows = [[str(x['mid']), x['author']] for x in d.get('result') or []
                        if int(x.get('typeid') or 0) in tids and x.get('mid')]
                save(path, rows)
                print(zone, word, page, len(rows), flush=True)
            yield from read(path)


def select(api, zones):
    file = BASE / 'selected.json'
    groups = read(file) if file.exists() else {z: {} for z in ZONES}
    used = {mid for group in groups.values() for mid in group}
    pools = {z: candidates(api, z) for z in zones if len(groups[z]) < 15}
    checked = set()
    while pools:
        for zone in list(pools):
            item = next(pools[zone], None)
            if item is None:
                del pools[zone]
                continue
            mid, name = item
            if mid in used or mid in checked:
                continue
            checked.add(mid)
            path = BASE / 'fans' / f'{mid}.json'
            if not path.exists():
                save(path, api.get('relation/stat', vmid=mid)['follower'])
            fans = read(path)
            if fans <= 1_000_000:
                continue
            print(zone, name, fans, flush=True)
            items = videos(api, mid)
            if len(items) == 15:
                groups[zone][mid] = dict(name=name, fans=fans, videos=items)
                used.add(mid)
                save(file, groups)
                if len(groups[zone]) == 15:
                    del pools[zone]
    return groups


def compact(r):
    return [r['rpid'], r['ctime'], r['member']['uname'], strip_reply_prefix(r['content']['message'])]


def read_done(path):
    result = read(path)
    for row in result['rows']:
        row['content'] = strip_reply_prefix(row['content'])
    return result


def collect(api, aid):
    dest = BASE / 'done' / f'{aid}.json'
    if dest.exists():
        return read_done(dest)
    offset = 0
    roots, seen = {}, set()
    for page in range(1, 4):
        path = BASE / 'hot' / f'{aid}-{page}.json'
        if not path.exists():
            d = api.get('v2/reply/wbi/main', type=1, oid=aid, mode=3, next=offset)
            cursor = d['cursor']
            rows = d['replies'] or []
            if cursor['mode'] != 3 or (not rows and not cursor['is_end']):
                raise RuntimeError('热评响应异常', aid, page)
            nxt = cursor.get('next')
            if not cursor['is_end'] and page < 3 and (not nxt or offset >= nxt):
                raise RuntimeError('热评游标异常', aid, page)
            if rows and all(r['rpid'] in seen for r in rows):
                raise RuntimeError('热评重复页', aid, page)
            save(path, [cursor['is_end'], nxt, [
                [compact(r), r['rcount'], [compact(c) for c in r.get('replies') or []]]
                for r in rows if r['ctime'] < UNTIL], [r['rpid'] for r in rows]])
        end, offset, batch, ids = read(path)
        seen.update(ids)
        for root, count, children in batch:
            roots.setdefault(root[0], (root, count, children))
        if end:
            break
    out, emitted = [], set()
    for root, count, children in roots.values():
        if count > len(children):
            path = BASE / 'sub' / f'{aid}-{root[0]}.json'
            if not path.exists():
                d = api.get('v2/reply/reply', type=1, oid=aid, root=root[0], pn=1, ps=20)
                if d['page']['num'] != 1:
                    raise RuntimeError('子评论页码异常', aid)
                save(path, [compact(r) for r in d['replies'] or [] if r['ctime'] < UNTIL])
            children = read(path)
        for rid, created, username, content in [root, *children[:20]]:
            if created < UNTIL and rid not in emitted:
                out.append(dict(username=username, content=strip_reply_prefix(content)))
                emitted.add(rid)
    result = dict(pages=page, roots=len(roots), rows=out)
    save(dest, result)
    return result


def export(groups):
    audit = io.StringIO()
    table = csv.writer(audit, delimiter='\t')
    table.writerow(['分区', 'UP主', 'UID', '采集时粉丝数', '状态', 'BV号', '已取热评页', '缺失子评论页', '主评论数', '子评论数'])
    finished, authors, files = {}, set(), {}
    covered = 0
    for zone in ZONES:
        rows = []
        for mid, u in groups[zone].items():
            if mid in authors or u['fans'] <= 1_000_000 or len(u['videos']) != 15:
                raise ValueError('名单异常', mid)
            authors.add(mid)
            if len({v['bvid'] for v in u['videos']}) != 15:
                raise ValueError('同一作者的投稿重复', mid)
            for v in u['videos']:
                if v['created'] >= BEFORE:
                    raise ValueError('视频异常', v['bvid'])
                path = BASE / 'done' / f"{v['aid']}.json"
                if not path.exists():
                    continue
                covered += 1
                if v['bvid'] in finished:
                    aid, owner = finished[v['bvid']]
                    if aid != v['aid']:
                        raise ValueError('BV 与 AV 不一致', v['bvid'])
                    table.writerow([zone, u['name'], mid, u['fans'], f'共用，已计入 UID {owner}',
                                    v['bvid'], '', 0, 0, 0])
                    continue
                d = read_done(path)
                finished[v['bvid']] = (v['aid'], mid)
                rows.extend(d['rows'])
                table.writerow([zone, u['name'], mid, u['fans'], '完整', v['bvid'],
                                ','.join(map(str, range(1, d['pages']+1))), 0, d['roots'], len(d['rows'])-d['roots']])
        print(zone, len(groups[zone]), '名 UP 主', len(rows), '条评论')
        files[zone + '区.json'] = json.dumps(rows, ensure_ascii=False, indent=2)
    if not finished:
        return False
    complete = covered == 675 and all(len(groups[z]) == 15 for z in ZONES)
    target = BASE / ('comments.zip' if complete else 'partial.zip')
    tmp = target.with_suffix('.tmp')
    with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED) as z:
        for name, data in files.items():
            z.writestr(name, data)
        z.writestr('核对表.tsv', '\ufeff' + audit.getvalue())
    with zipfile.ZipFile(tmp) as z:
        if z.testzip():
            raise ValueError('ZIP 校验失败')
    tmp.replace(target)
    print(target, covered, '/ 675，去重后视频数', len(finished))
    return complete


def main():
    os.umask(0o077)
    file = BASE / 'selected.json'
    if '--export' in sys.argv:
        return export(read(file))
    token = os.environ.pop('SESSDATA', None) or getpass.getpass('SESSDATA: ').strip()
    api = Client(token)
    try:
        for zones in (('鬼畜', '美食'), ('番剧',)):
            groups = select(api, zones)
            users = {z: list(groups[z].values()) for z in zones}
            jobs = {}
            for i in range(15):
                for j in range(15):
                    for zone in zones:
                        if i < len(users[zone]):
                            user = users[zone][i]
                            v = user['videos'][j]
                            if not (BASE / 'done' / f"{v['aid']}.json").exists():
                                jobs.setdefault(v['aid'], (zone, user['name'], v['bvid']))
            with ThreadPoolExecutor(3) as pool:
                pending = set()
                while jobs or pending:
                    while jobs and len(pending) < 3:
                        aid = next(iter(jobs))
                        print(*jobs.pop(aid), flush=True)
                        pending.add(pool.submit(collect, api, aid))
                    done, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for future in done:
                        future.result()
                    export(groups)
    finally:
        if file.exists():
            complete = export(read(file))
        else:
            complete = False
    return complete


if __name__ == '__main__':
    sys.exit(0 if main() else 1)
