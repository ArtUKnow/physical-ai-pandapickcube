"""Cross-check the published data using only the Python standard library."""
import csv
from pathlib import Path
import unittest

from settings import EPISODES, TRIALS
from summarize import measure


def records(name):
    with (Path(__file__).resolve().parents[1] / "data" / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


class RecordedResults(unittest.TestCase):
    def test_published_results(self):
        summary = records("summary")
        episodes = records("episodes")
        curves = records("curves")
        self.assertEqual([x["trial"] for x in summary], [t.name for t in TRIALS])
        self.assertEqual(len(episodes), len(TRIALS) * len(EPISODES))
        self.assertEqual(set(x["trial"] for x in curves), {t.name for t in TRIALS})
        for result, trial in zip(summary, TRIALS, strict=True):
            with self.subTest(trial=trial.name):
                rows = [dict(seed=int(row["seed"]), reward=float(row["reward"]),
                             error_m=float(row["error_m"]), success=int(row["success"]),
                             grasp=int(row["grasp"]))
                        for row in episodes if row["trial"] == trial.name]
                for key, value in measure(rows).items():
                    self.assertAlmostEqual(float(result[key]), value)
                scores = [row for row in curves if row["trial"] == trial.name]
                it = [int(x["iteration"]) for x in scores]
                self.assertEqual(it, list(range(it[0], trial.iterations)))
                final = float(scores[-1]["mean_reward"])
                self.assertEqual(float(result["mean_reward"]), final)
                self.assertAlmostEqual(float(result["delta_reward"]),
                                       final - float(summary[0]["mean_reward"]))
                self.assertEqual(int(result["delta_sr_pp"]),
                                 10 * (int(result["sr_k"]) - int(summary[0]["sr_k"])))
                self.assertGreater(int(result["seconds"]), 0)
