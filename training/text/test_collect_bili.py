import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
import zipfile

import collect_bili as b


def reply(rid, when, count=0):
    return dict(rpid=rid, ctime=when, member=dict(uname="用户"), content=dict(message="同一正文"),
                rcount=count, replies=[])


class BiliTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = patch.object(b, "BASE", Path(tmp.name))
        base.start()
        self.addCleanup(base.stop)

    def test_reply_prefix(self):
        row = reply(1, 0)
        row['content']['message'] = ' 回复 @甲 :回复＠乙： 正文 @丙 :你好'
        self.assertEqual(b.compact(row)[-1], '正文 @丙 :你好')
        path = b.BASE / 'done/1.json'
        b.save(path, dict(rows=[dict(content='回复 @甲 :正文'), dict(content='回复 @甲 没有冒号')]))
        self.assertEqual([r['content'] for r in b.collect(None, 1)['rows']], ['正文', '回复 @甲 没有冒号'])

    def test_hot(self):
        def get(endpoint, **params):
            if endpoint.endswith('/reply'):
                self.assertEqual((params['pn'], params['root']), (1, 1))
                return dict(page=dict(num=1), replies=[reply(20, b.UNTIL-1), reply(21, b.UNTIL)])
            self.assertEqual(params['mode'], 3)
            n = {0: 1, 2: 2, 3: 3}[params['next']]
            return dict(cursor=dict(mode=3, is_end=False, next=n+1),
                        replies=[reply(1, b.UNTIL-1, 7), reply(n+1, b.UNTIL-1), reply(10, b.UNTIL)])
        api = Mock()
        api.get.side_effect = get
        data = b.collect(api, 1)
        self.assertEqual((data['pages'], data['roots'], len(data['rows'])), (3, 4, 5))
        self.assertEqual(data['rows'], [dict(username='用户', content='同一正文')]*5)
        self.assertEqual(b.collect(api, 1), data)
        self.assertEqual(api.get.call_count, 4)

    def test_videos(self):
        api = Mock()
        api.get.return_value = dict(list=dict(vlist=[
            dict(aid=i, created=b.BEFORE-i, bvid=str(i)) for i in range(-5, 23)]))
        self.assertEqual([x['aid'] for x in b.videos(api, '1')], list(range(1, 16)))

    def test_zip(self):
        groups = {z: {} for z in b.ZONES}
        for z, group in groups.items():
            for i in range(15):
                mid = str(list(groups).index(z)*15+i)
                videos = []
                for j in range(15):
                    aid = int(mid)*15+j
                    videos.append(dict(aid=aid, bvid=str(aid), created=b.BEFORE-1))
                    b.save(b.BASE/'done'/f'{aid}.json', dict(pages=3, roots=1, rows=[dict(username=z,content='原文')]))
                group[mid] = dict(name='作者', fans=1000001, videos=videos)
        self.assertTrue(b.export(groups))
        with zipfile.ZipFile(b.BASE/'comments.zip') as archive:
            self.assertEqual(len(archive.namelist()), 4)
            for zone in groups:
                self.assertEqual(len(json.loads(archive.read(zone+'区.json'))), 225)
        for mid in ('16', '17'):
            groups['鬼畜'][mid]['videos'][0] = groups['鬼畜']['15']['videos'][0]
        self.assertTrue(b.export(groups))
        with zipfile.ZipFile(b.BASE/'comments.zip') as archive:
            self.assertEqual(len(json.loads(archive.read('鬼畜区.json'))), 223)
            self.assertEqual(archive.read('核对表.tsv').decode().count('共用，已计入 UID 15'), 2)
        groups['番剧']['0']['fans'] = 1000000
        with self.assertRaises(ValueError):
            b.export(groups)

    def test_short_thread(self):
        r = reply(1, b.UNTIL-100, 2)
        r['replies'] = [reply(2, b.UNTIL-1), reply(3, b.UNTIL)]
        api = Mock()
        api.get.return_value = dict(cursor=dict(mode=3, is_end=True), replies=[r])
        result = b.collect(api, 42)
        self.assertEqual(api.get.call_count, 1)
        self.assertEqual((result['pages'], len(result['rows'])), (1, 2))

    def test_repeat(self):
        api = Mock()
        api.get.side_effect = [dict(cursor=dict(mode=3, is_end=False, next=n),
                                    replies=[reply(1, b.UNTIL-1)]) for n in (2, 3)]
        with self.assertRaisesRegex(RuntimeError, '重复页'):
            b.collect(api, 1)
        self.assertFalse((b.BASE/'done'/'1.json').exists())

    def test_priority(self):
        groups = {z: {} for z in b.ZONES}
        for z in ('鬼畜', '美食'):
            for i in range(15):
                groups[z][str(i)] = dict(name=z, videos=[
                    dict(aid=f'{z}-{i}-{j}', bvid=str(j)) for j in range(15)])
        b.save(b.BASE/'selected.json', groups)
        from threading import Barrier
        first_three = Barrier(3, timeout=5)
        calls = []

        def collect(api, aid):
            calls.append(aid)
            if aid in ('鬼畜-0-0', '美食-0-0', '鬼畜-0-1'):
                first_three.wait()

        def discover(api, zone):
            self.assertEqual(zone, '番剧')
            self.assertEqual(len(calls), 450)
            return iter(())

        with patch.object(b, 'Client'), patch.dict(b.os.environ, {'SESSDATA': 'test'}), \
                patch.object(b, 'candidates', discover), patch.object(b, 'export'), \
                patch.object(b, 'collect', collect), patch('builtins.print'):
            b.main()
        self.assertCountEqual(calls[:3], ['鬼畜-0-0', '美食-0-0', '鬼畜-0-1'])
        self.assertEqual(len(set(calls)), 450)

    def test_stagger(self):
        api = b.Client.__new__(b.Client)
        api.pause_lock = b.Lock()
        api.next_start = 0
        api.pause_until = 10
        with patch.object(b.time, 'monotonic', side_effect=[3, 10, 10, 11, 11, 12]), \
                patch.object(b.time, 'sleep') as sleep, patch.object(b.random, 'uniform', return_value=3):
            for _ in range(3):
                api.wait_for_slot()
            self.assertEqual([x.args[0] for x in sleep.call_args_list], [3, 7, 3, 1, 3, 1])
