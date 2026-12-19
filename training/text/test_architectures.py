import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from prepare_expanded import assign, cached_rows


class ExpandedTest(unittest.TestCase):
    def test_stratified_holdout_preserves_old_boundaries(self):
        previous = {i: 'test' if i < 20 else 'valid' if i < 40 else 'train' for i in range(100)}
        areas = {i: 'a' for i in range(200)}
        mapping = assign(previous, areas)
        self.assertEqual(mapping, assign(previous, dict(reversed(list(areas.items())))))
        for start in [0, 100]:
            subset = [mapping[i] for i in range(start, start + 100)]
            self.assertEqual(subset.count('test'), 5)
            self.assertEqual(subset.count('valid'), 10)
        for i in previous:
            if mapping[i] != 'train':
                self.assertEqual(mapping[i], previous[i])

    def test_cache_excludes_known_videos_and_normalized_duplicates(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)
            (cache / 'done').mkdir()
            videos = [dict(bvid=str(i), aid=i) for i in range(3)]
            selected = {'美食': {'u': {'videos': videos}}}
            (cache / 'selected.json').write_text(json.dumps(selected))
            for i, texts in enumerate([['old'], ['回复 @甲 : Ａ B', '\ufeff', '好吃', ' 好 吃 ']]):
                rows = [dict(content=t, username='unknown') for t in texts]
                (cache / 'done' / f'{i}.json').write_text(json.dumps(dict(rows=rows)))
            self.assertEqual(list(cached_rows(cache, {'0': 'train'}, {'ab'})),
                             [dict(question='1', label=0, source='美食区', text='好吃')])


@unittest.skipUnless(importlib.util.find_spec('torch'), 'requires the text training environment')
class EncoderTest(unittest.TestCase):
    def test_depthwise_reparameterization(self):
        import torch
        from architectures import RepConv17
        torch.set_num_threads(1)
        layer = RepConv17(8)
        x = torch.randn(4, 8, 24)
        fused = layer(x)
        reference = sum(branch(x) for branch in layer.branches)
        torch.testing.assert_close(fused, reference)
        fused.sum().backward()
        for branch in layer.branches:
            self.assertIsNotNone(branch.weight.grad)

    def test_padding_does_not_change_logit(self):
        import torch
        from architectures import MultiScaleCNN, RichAttention
        torch.set_num_threads(1)
        for encoder in [MultiScaleCNN, RichAttention]:
            weights = torch.randn(12, 32)
            weights[0].zero_()
            model = encoder(weights).eval()
            x = torch.tensor([[2, 5, 3, 0], [2, 7, 8, 3]])
            torch.testing.assert_close(model(x), model(torch.nn.functional.pad(x, (0, 124))))


@unittest.skipUnless(importlib.util.find_spec('onnxruntime'), 'requires the text evaluation environment')
class BenchmarkTest(unittest.TestCase):
    def test_apply_frozen_threshold_even_if_test_budget_exceeded(self):
        from compare_architectures import evaluate, PRIMARY
        rows = [dict(text='positive', source='a', label=1), dict(text='negative', source='b', label=0)]
        cal = evaluate(rows, [1.0, 0.0], None)
        test = evaluate(rows, [1.0, 1.0], cal['thresholds'])
        self.assertEqual(test['points'][PRIMARY]['fp'], 1)
        self.assertEqual(test['points'][PRIMARY]['tp'], 1)
        self.assertEqual(test['ap'], 0.5)

    def test_equal_branches_and_video_intervals(self):
        import numpy as np
        from compare_architectures import paired_intervals
        from score_ensemble import combine
        scores = combine(dict(cnn=np.array([1.]), multiscale=np.array([2.]),
                              attention=np.array([3.]), linear=np.array([4.])))
        self.assertEqual(scores['neural'][0], 2.)
        self.assertEqual(scores['hybrid'][0], 3.)
        rows = [dict(question='x', label=1), dict(question='y', label=0)]
        self.assertEqual(paired_intervals(rows, [False, True], [True, False]),
                         {'recall': [1., 1.], 'fpr': [-1., -1.]})


class DistillationTest(unittest.TestCase):
    def test_short_boundary_and_centered_targets(self):
        from distill_pro import short, soft_targets
        self.assertTrue(short({'text': '  ' + '鱼' * 24}))
        self.assertFalse(short({'text': '鱼' * 25}))
        rows = [dict(label=0), dict(label=1)]
        center, targets = soft_targets(rows, [-8, -4])
        self.assertEqual(center, -6)
        self.assertLess(targets[0], 0.5)
        self.assertAlmostEqual(sum(targets), 1)
        self.assertEqual(targets, soft_targets(rows, [-2, 2])[1])
        for bad in ([1], [1, float('nan')]):
            with self.assertRaises(ValueError):
                soft_targets(rows, bad)

    def test_balanced_deterministic_sample(self):
        from distill_pro import sample
        rows = [dict(label=i % 2, text=str(i)) for i in range(17000)]
        rows.append(dict(label=0, text='字' * 25))
        result = sample(rows)
        self.assertEqual(result, sample(reversed(rows)))
        self.assertEqual(len(result), 16384)
        self.assertEqual(sum(r['label'] for r in result), 8192)
        self.assertNotIn(rows[-1], result)


class HybridDistillationTest(unittest.TestCase):
    def test_temperature_and_invalid_logits(self):
        from distill_hybrid import soft_targets
        lo, mid, hi = soft_targets([-2, 0, 2])
        self.assertAlmostEqual(lo, 0.26894142137)
        self.assertEqual(mid, 0.5)
        self.assertAlmostEqual(lo + hi, 1)
        for values in ([], [float('nan')], [float('inf')]):
            with self.assertRaises(ValueError):
                soft_targets(values)


@unittest.skipUnless(importlib.util.find_spec('onnxruntime'), 'requires the text evaluation environment')
class StrictShortTest(unittest.TestCase):
    def test_stricter_only_for_trimmed_short_comments(self):
        from strict_short import threshold
        self.assertEqual(threshold('  ' + '🐳' * 24 + '\ufeff', 1, 3), 3)
        self.assertEqual(threshold('🐳' * 25, 1, 3), 1)
        self.assertEqual(threshold('甲', 3, 1), 3)
