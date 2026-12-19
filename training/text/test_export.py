"""Compare the release ONNX classifier with the JS feature and score reference."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


@unittest.skipUnless(importlib.util.find_spec('onnxruntime') and importlib.util.find_spec('onnx'),
                     'requires the text training environment')
class ExportTest(unittest.TestCase):
    def test_release_thresholds(self):
        import numpy as np
        import onnxruntime as ort
        root = Path(__file__).resolve().parents[2]
        script = """
import fs from 'node:fs';
import { unpack, predict, features, embeddingChars, lengthDirection } from './training/text/training-features.mjs';
const m = unpack(JSON.parse(fs.readFileSync('inference/text/style.json')));
for (const text of ['你好', '甲'.repeat(24), '甲'.repeat(25), '  ㍿'.trim().repeat(24),
  '🐳'.repeat(24), '甲'.repeat(24) + ' 乙', '主人快看，那个小猫探头的瞬间太可爱了，差点把我的算力都萌化了。']) {
  const x = features(text, m.bins);
  console.log(JSON.stringify({expected: predict(text, m), feature_ids: [...x.keys()],
    feature_values: [...x.values()], codepoints: embeddingChars(text).map(c => c.codePointAt(0)),
    length_direction: lengthDirection(text), raw_length: [...text.trim()].length}));
}
"""
        data = subprocess.check_output(['node', '--input-type=module', '-e', script], cwd=root)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'text.onnx'
            subprocess.run([sys.executable, 'training/text/export-personas.py',
                            'inference/text/style.json', path], cwd=root, check=True)
            session = ort.InferenceSession(str(path), providers=['CPUExecutionProvider'])
            for line in data.splitlines():
                row = json.loads(line)
                expected = row.pop('expected')
                feeds = {k: np.asarray(v, dtype=np.float64 if k in ('feature_values', 'length_direction')
                                       else np.int64) for k, v in row.items()}
                score, threshold, hit = session.run(None, feeds)
                self.assertAlmostEqual(float(score), expected['score'], places=8)
                self.assertEqual(float(threshold), expected['threshold'])
                self.assertEqual(bool(hit), expected['likeDeepSeek'])
