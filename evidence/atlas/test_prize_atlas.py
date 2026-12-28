"""Regression checks on eligibility, reference masking and arithmetic."""

import json
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prize_report as report
import prize_sites
from prize_transfer import blend


class DenseTest(unittest.TestCase):
    def test_masked(self):
        y, x = np.indices((13, 13))
        g = np.stack([x * 2 + 40, y * 2 + 40, x * 0 + 60], axis=-1).astype("f")
        a = next(prize_sites.windows(g))
        g[5:8, 5:8] += 20
        b = next(prize_sites.windows(g))
        self.assertEqual(a[0], b[0])
        np.testing.assert_array_equal(a[1], b[1])
        self.assertEqual((b[1][..., 0] == -1).sum(), 9)

    def test_invalid(self):
        g = np.zeros((13, 13, 3))
        g[0] = -1
        self.assertEqual(list(prize_sites.windows(g)), [])

    def test_follow(self):
        a = np.full((9, 3), 20.0)
        np.testing.assert_allclose(blend(a, a + 10), 21)
        for bad in (a - 22, a[:-1], a * np.nan):
            with self.assertRaises(ValueError):
                blend(a, bad)

    def test_ledger(self):
        a, b = json.loads((report.DOC / "atlas.json").read_text())
        self.assertEqual(report.check(a, False)["points"], 9926)
        self.assertEqual(report.check(b, True)["points"], 5052)
        a["rows"][0]["ss"]["plate"] += 1
        with self.assertRaises(ValueError):
            report.check(a, False)
        b["rows"][1]["id"] = 1
        with self.assertRaises(ValueError):
            report.check(b, True)


if __name__ == "__main__":
    unittest.main()
