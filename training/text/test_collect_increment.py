from collections import Counter
import unittest

import collect_increment as inc


class IncrementTest(unittest.TestCase):
    def test_mix(self):
        videos = list(inc.SWAPS) + list(inc.SWAPS.values()) + list(range(32))
        modes, endings = Counter(), Counter()
        for i, bv in enumerate(videos):
            jobs = list(inc.plan(bv, i))
            self.assertEqual(len(set(job[:2] for job in jobs)), 60)
            self.assertEqual(Counter(j[0] for j in jobs), dict.fromkeys(inc.q.CARDS + inc.q.RICH_CARDS, 10))
            self.assertEqual(Counter(j[3] for j in jobs), {True: 10, False: 10, None: 40})
            if bv in inc.SWAPS:
                self.assertFalse(any(j[4] for j in jobs))
            modes.update(j[2] for j in jobs)
            endings.update(j[4] for j in jobs if j[4])
        self.assertEqual(modes, dict(original=960, rich=720, guided=360, fewshot=240, targeted=120))
        self.assertEqual(endings, dict.fromkeys(inc.ENDINGS, 40))

    def test_ending(self):
        self.assertTrue(inc.matches_ending("13小时拼出这种流动感，这耐心我服", "我服"))
        self.assertTrue(inc.matches_ending("看完才懂，这个花了三年才想出来的解法我服。", "我服"))
        self.assertFalse(inc.matches_ending("解法不错，我服。", "我服"))
        self.assertFalse(inc.matches_ending("看完才懂，这个解法我服了", "我服"))

    def test_key(self):
        self.assertEqual(inc.key("@wenxig 这手速，我服！"), inc.key("这手速我服"))
        self.assertNotEqual(inc.key("我认"), inc.key("我信"))
