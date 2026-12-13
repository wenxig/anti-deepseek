import json
from pathlib import Path
import tempfile
import unittest

from sequence import HEAD, LENGTH, encode, metrics, ranking, read_split, text_keys


class SequenceTest(unittest.TestCase):
    def test_codepoints_and_head_tail(self):
        vocab = {'甲': 5, '🐳': 6}
        self.assertEqual(encode(' 甲🐳? ', vocab)[:6], [2, 5, 6, 1, 3, 0])
        self.assertEqual(encode('甲' * 126, vocab), [2] + [5] * 126 + [3])
        self.assertEqual(encode('甲' * 82 + '🐳' * 45, vocab),
                         [2] + [5] * HEAD + [4] + [6] * (LENGTH - HEAD - 3) + [3])
        with self.assertRaises(ValueError):
            encode('  ', vocab)

    def test_tied_scores_are_indivisible(self):
        labels = [1, 0, 1, 0]
        scores = [2, 1, 1, 1]
        ap, threshold = ranking(labels, scores, budget=0.5)
        self.assertEqual(ap, 0.75)
        self.assertEqual(metrics(labels, scores, threshold)['fp'], 0)
        self.assertEqual(metrics(labels, scores, threshold)['tp'], 1)
        ap, threshold = ranking([1, 0], [1, 1], budget=0)
        self.assertEqual(ap, 0.5)
        self.assertGreater(threshold, 1)

    def test_split_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'videos.json').write_text('{"a":"valid","b":"valid"}')
            rows = [dict(question='a', text='首行\u2028尾行', label=1),
                    dict(question='b', text='另一条', label=0)]
            def save():
                (root / 'valid.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))
            save()
            self.assertEqual(read_split(root, 'valid'), rows)
            rows[0]['mode'] = 'targeted'
            save()
            with self.assertRaises(ValueError):
                read_split(root, 'valid')
            rows[0].pop('mode')
            rows[1]['question'] = 'c'
            save()
            with self.assertRaises(ValueError):
                read_split(root, 'valid')
        with self.assertRaises(ValueError):
            text_keys([dict(text='Ａ a'), dict(text='aA')])
