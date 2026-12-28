"""Offline cross-checks, independent of CUDA, Torch and JAX."""
import copy
import json
import math
from unittest import TestCase

from verify_ik import HERE, validate


class TestMotion(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = json.loads((HERE / "data/ik_eval.json").read_text())

    def test_recorded_series(self):
        main, paired = validate(self.rows)
        self.assertEqual(len(main), 50)
        self.assertEqual(len(paired), 10)
        self.assertTrue(all(row["steps"] == 150 for row in self.rows))

    def test_no_selection_or_duplication(self):
        with self.assertRaises(ValueError):
            validate(self.rows[1:])
        duplicate = copy.deepcopy(self.rows)
        duplicate[1].update({k: duplicate[0][k] for k in ("box", "goal")})
        with self.assertRaisesRegex(ValueError, "repeated"):
            validate(duplicate)

    def test_threshold_is_strict(self):
        edited = copy.deepcopy(self.rows)
        edited[0].update(goal=[0, 0, .30], final=[.05, 0, .30], max_z_m=.30,
                         error_m=.05, grasp=1, success=0)
        validate(edited)
        edited[0]["success"] = 1
        with self.assertRaisesRegex(ValueError, "inconsistent success"):
            validate(edited)

    def test_inconsistent_distance(self):
        edited = copy.deepcopy(self.rows)
        edited[0]["error_m"] += .001
        with self.assertRaisesRegex(ValueError, "distance"):
            validate(edited)

    def test_bad_positions(self):
        edited = copy.deepcopy(self.rows)
        edited[-1]["final"][2] = math.nan
        with self.assertRaisesRegex(ValueError, "position"):
            validate(edited)
