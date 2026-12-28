import copy
import json
from unittest import TestCase

from verify_comparison import DATA, verify_switch, verify_traces
from verify_ik import validate


class TestPairing(TestCase):
    @classmethod
    def setUpClass(cls):
        _, cls.reference = validate(json.loads((DATA / "ik_eval.json").read_text()))
        cls.initial = json.loads((DATA / "handover.json").read_text())

    def test_checkpoints(self):
        verify_traces(json.loads((DATA / "traces.json").read_text()))

    def test_each_model_once_per_seed(self):
        verify_switch(self.initial, self.reference)
        invalid = copy.deepcopy(self.initial)
        invalid[-1] = invalid[0]
        with self.assertRaisesRegex(ValueError, "unexpected pair"):
            verify_switch(invalid, self.reference)

    def test_changed_starts_rejected(self):
        invalid = copy.deepcopy(self.initial)
        invalid[0]["box"][0] += .02
        with self.assertRaisesRegex(ValueError, "unmatched box"):
            verify_switch(invalid, self.reference)

    def test_missing_policy_actions_rejected(self):
        invalid = copy.deepcopy(self.initial)
        invalid[0]["prefix"].pop()
        with self.assertRaisesRegex(ValueError, "handover"):
            verify_switch(invalid, self.reference)
