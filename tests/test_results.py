import unittest

from settings import EPISODES, TRIALS
from summarize import measure, read_log


class ResultsTest(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(seed=s, error_m=0.05, grasp=1, success=0, reward=1.0)
                     for s in EPISODES]

    def test_strict_threshold_and_grasp(self):
        self.rows[0].update(error_m=0.049, success=1)
        self.assertEqual(measure(self.rows), dict(sr_k=1, grasps=10, mean_error_cm=4.99))

    def test_no_missing_or_duplicate_episodes(self):
        with self.assertRaises(ValueError):
            measure(self.rows[:-1])
        self.rows[1]["seed"] = self.rows[0]["seed"]
        with self.assertRaises(ValueError):
            measure(self.rows)

    def test_reject_inconsistent_result(self):
        self.rows[0]["success"] = 1
        with self.assertRaises(ValueError):
            measure(self.rows)

    def test_nonfinite(self):
        self.rows[1]["reward"] = float("nan")
        with self.assertRaises(ValueError):
            measure(self.rows)

    def test_log(self):
        raw = ("Learning iteration 0/2\nLearning iteration 1/2\n"
               "Mean reward: 3.75\nОбучение завершено за 123 с")
        self.assertEqual(read_log(raw, 2), ({1: 3.75}, 123))
        for bad in (raw[:-12], raw.replace("3.75", "nan"), raw[24:]):
            with self.assertRaises(ValueError):
                read_log(bad, 2)

    def test_single_intervention(self):
        template = "    raw_env = registry.load(ENV_NAME, config=env_cfg)"
        for i, t in enumerate(TRIALS):
            src = t.train_source(template)
            self.assertEqual(src.count("env_cfg.reward_config.scales."), int(i >= 2))
            self.assertEqual(t.iterations, 500 if i == 1 else 1001)
            self.assertEqual(src.count("env_cfg.sim_dt = 0.0025"), 1)
            self.assertTrue(src.endswith(template))
