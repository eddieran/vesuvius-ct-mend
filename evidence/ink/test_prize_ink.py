"""Invariants of the straight-run assay on synthetic masks only."""
from copy import deepcopy
import unittest

import numpy as np

import prize_ink as study
import prize_ink_worker as worker


class InkTests(unittest.TestCase):
    def test_sites(self):
        m = worker.masks()
        self.assertEqual((m > 0).sum(), 625)
        self.assertEqual(np.bincount(m.ravel())[1:].tolist(), [25]*25)
        pixels, support = worker.stencil()
        self.assertEqual(np.bincount(pixels.ravel())[1:].tolist(), [10000]*25)
        self.assertEqual(support.sum(), 460000)
        self.assertFalse(np.any((pixels > 0) & ~support))

    def test_no_leak_in_control(self):
        shape = (2, 4, 4)
        x = np.arange(np.prod(shape), dtype=np.uint8).reshape(shape)
        m = np.eye(4, dtype=bool)
        changed = x.copy()
        changed[:, m] = 200
        for k in ("median", "zero"):
            a, b = worker.blank(x, m, k), worker.blank(changed, m, k)
            np.testing.assert_array_equal(a, b)
            np.testing.assert_array_equal(a[:, ~m], x[:, ~m])

    def test_continuous(self):
        rows = np.ones((21, 21), bool)
        rows[7, 2] = False
        for axis in (0, 1):
            self.assertEqual(study.continuous(rows, axis).sum(), 20)
        with self.assertRaises(ValueError):
            study.continuous(rows, 1, 22)

    def test_unknowns_are_excluded(self):
        y = np.ones((21, 21), bool)
        use = y.copy()
        use[1, 2] = False
        p = {k: y.copy() for k in study.MODELS}
        p["mend"][3, 2] = False
        c = study.measure(y, use, p)
        self.assertEqual(c["pixels"]["mend"], [439, 0, 1, 0])
        self.assertEqual(c["runs21"]["mend"], [39, 0, 1, 0])
        self.assertEqual(c["runs21"]["vc"], [40, 0, 0, 0])

    def test_bridging_a_blank(self):
        true = np.ones((21, 21), bool)
        y = true.copy()
        y[10, 10] = False
        c = study.measure(y, true, {k: true for k in study.MODELS})
        self.assertEqual(c["runs21"]["mend"], [40, 2, 0, 0])
        self.assertIsNone(study.metrics([0, 0, 0, 100])["f05"])
        self.assertAlmostEqual(study.metrics([4, 1, 1, 10])["f05"], .8)

    def test_unequal_support_fails(self):
        y = np.ones((21, 21), bool)
        c = study.measure(y, y, {k: y for k in study.MODELS})
        wrong = deepcopy(c)
        wrong["pixels"]["vc"][0] -= 1
        with self.assertRaises(ValueError):
            study.pool([wrong, c])

    def test_rejected_case_kept(self):
        y = np.ones((21, 21), bool)
        c = study.measure(y, y, {k: y for k in study.MODELS})
        sites = [dict(id=i+1, allow=[True, True, i > 0], **c) for i in range(25)]
        totals = study.summary(sites, c)
        self.assertEqual(len(totals["common_sites"]), 24)
        self.assertEqual(totals["all"]["pixels"]["vc"]["counts"][0], 25*441)
        self.assertEqual(totals["common"]["pixels"]["mend"]["counts"][0], 24*441)


if __name__ == "__main__":
    unittest.main()
