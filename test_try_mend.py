"""Regression checks for a fresh trial and for an unexpected handoff."""
import copy
from pathlib import Path
import importlib.util
import unittest

spec = importlib.util.spec_from_file_location("trial", Path(__file__).with_name("try_mend.py"))
trial = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trial)
OK = {"ok": False, "sections": [{"id": 1, "gapfill": "pass", "planes": 144,
      "blocked_by": ["directional", "xy"], "above_limit_z": [3157, 3158, 3159],
      "focus_xyz": [4317, 2985, 3159], "max_xy": 23.54102}]}


class Trial(unittest.TestCase):
    def test_refusal(self):
        self.assertEqual(trial.validate(OK, False)["planes"], 144)

    def test_partial_or_success(self):
        for result in [{}, {"ok": False}, {**OK, "ok": True},
                       {**OK, "sections": OK["sections"] * 2}]:
            with self.assertRaises(ValueError):
                trial.validate(result, False)

    def test_unexpected_output(self):
        with self.assertRaises(ValueError):
            trial.validate(OK, True)

    def test_different_observation(self):
        for key, value in dict(id=2, gapfill="failed", planes=143, blocked_by=["xy"],
                               max_xy=20, above_limit_z=[3159], focus_xyz=[1, 2, 3]).items():
            case = copy.deepcopy(OK)
            case["sections"][0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                trial.validate(case, False)


if __name__ == "__main__":
    unittest.main()
