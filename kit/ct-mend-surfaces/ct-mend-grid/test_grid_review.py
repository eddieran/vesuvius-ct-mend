"""Regression checks for the separate elastic review precaution."""

import unittest
from unittest.mock import patch

import numpy as np

import grid_review as gr
import test_grid_mend as fixtures


class Precautions(unittest.TestCase):
    def setUp(self):
        case = fixtures.SelectionTests()
        case.setUp()
        self.addCleanup(case.doCleanups)
        self.case = case
        self.mask = gr.gm.mend.invalid(case.grid)
        self.surface = case.grid.copy()
        self.surface[self.mask] = [2, 3, 4]

    def check(self, shortening, peak, converges=True):
        trial = self.surface.copy()
        trial[self.mask, 2] += peak
        with (
            patch.object(gr.strain_mend, "compression", return_value=shortening),
            patch.object(gr.fold_mend, "direction_prior", return_value=trial) as prior,
            patch.object(gr.strain_mend, "relaxed", return_value=(trial, converges)),
        ):
            out = gr.assess(self.surface, self.mask)
            if shortening > 0.01 and np.isfinite(shortening):
                np.testing.assert_array_equal(prior.call_args.args[0], self.case.grid)
            return out

    def test_fixed_boundaries(self):
        self.assertIsNone(self.check(0.01, 25)["peak"])
        self.assertFalse(self.check(0.02, 10)["warn"])
        self.assertTrue(self.check(0.02, 10.1)["warn"])
        self.assertTrue(self.check(0.02, 1, False)["warn"])

    def test_nonfinite(self):
        with self.assertRaises(ValueError):
            self.check(float("nan"), 10)
        with self.assertRaises(ValueError):
            self.check(0.02, np.inf)

    def test_exclude_before_writing(self):
        c = self.case
        c.plan()
        with (
            patch.object(gr, "assess", side_effect=[{"warn": False}, {"warn": True}]),
            self.assertRaisesRegex(ValueError, "elastic hold"),
        ):
            gr.export(c.src, c.volume, c.out, c.dest, [1, 2])
        self.assertFalse(c.dest.exists())
        for ids in [[0], [3], [2, 2], []]:
            with self.assertRaises(ValueError):
                gr.export(c.src, c.volume, c.out, c.dest, ids)
        dest = gr.export(c.src, c.volume, c.out, c.dest, [2])
        grid = gr.gm.read_grid(dest)[0]
        self.assertTrue((grid[3:5, 3:5] == -1).all())
        self.assertTrue((grid[3:5, 10:12] >= 0).all())


if __name__ == "__main__":
    unittest.main()
