import csv
import json
from pathlib import Path
import tempfile
import unittest

from settings import EPISODES, TRIALS
from summarize import summarize


class ExportTest(unittest.TestCase):
    def test_comparison(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i, t in enumerate(TRIALS):
                folder = root / 'logs' / t.name
                folder.mkdir(parents=True)
                rows = [dict(seed=s, error_m=.050 if j < i else .049,
                             success=int(j >= i), grasp=1, reward=6.0)
                        for j, s in enumerate(EPISODES)]
                (folder / 'eval.json').write_text(json.dumps(rows))
                log = [f'Learning iteration {n}/{t.iterations}\nMean reward: {i+1.5}\n'
                       for n in range(t.iterations)]
                (root / f'{t.name}.log').write_text(''.join(log) + 'Обучение завершено за 43 с')
            out = root / 'data'
            summarize(root, out)
            with (out / 'summary.csv').open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), len(TRIALS))
            for i, row in enumerate(rows):
                self.assertEqual(row['trial'], TRIALS[i].name)
                self.assertEqual(float(row['delta_sr_pp']), -10*i)
                self.assertEqual(float(row['delta_reward']), i)
            with (out / 'episodes.csv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f))), len(TRIALS)*len(EPISODES))
