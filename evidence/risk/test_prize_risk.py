"""Synthetic support and geometry tests for the optional CT Mend screen."""

import unittest

import numpy as np

from prize_risk import directional, eligible


def plane():
    y, x = np.mgrid[:11, :11]
    return np.stack([20*x + 1., 20*y + 1., 12. + x + 3*y], axis=-1)


def query(m):
    full = plane()
    cut = full.copy()
    cut[m] = -1
    return cut, full[m]


class DirectionalTests(unittest.TestCase):
    def setUp(self):
        self.m = np.pad(np.ones((7, 7), bool), 2)

    def test_linear_precision(self):
        cut, proposal = query(self.m)
        before = cut.copy()
        data, (a, b) = directional(cut, proposal)
        self.assertFalse(data["hold"])
        self.assertLess(data["peak"], 1e-10)
        np.testing.assert_array_equal(cut, before)
        np.testing.assert_allclose(a, proposal)
        np.testing.assert_allclose(b, proposal)

    def test_no_hidden_estimate_in_opinions(self):
        cut, pts = query(self.m)
        _, first = directional(cut, pts)
        changed = pts + (20, 30, 40)
        flag, second = directional(cut, changed)
        self.assertTrue(flag["hold"])
        np.testing.assert_array_equal(first, second)

    def test_threshold(self):
        cut, pts = query(self.m)
        pts[24, 0] += 20
        row, _ = directional(cut, pts)
        self.assertFalse(row["hold"])
        self.assertEqual(row["peak"], 20)
        self.assertEqual(row["local_yx"], [5, 5])
        pts[24, 0] += .0001
        self.assertTrue(directional(cut, pts)[0]["hold"])

    def test_cross_direction_disagreement(self):
        cut, pts = query(self.m)
        cut[5, 0, 2] += 35
        detail, _ = directional(cut, pts)
        self.assertTrue(detail["hold"])
        self.assertGreater(detail["peak"], 20)

    def test_single_anchor_between_two_runs(self):
        m = self.m.copy()
        m[5, 5] = False
        cut, pts = query(m)
        strict, _ = directional(cut, pts, linked=False)
        self.assertTrue(strict["hold"])
        self.assertIsNone(strict["peak"])
        detail, (u, v) = directional(cut, pts)
        self.assertFalse(detail["hold"])
        np.testing.assert_allclose(u, pts)
        np.testing.assert_allclose(v, pts)
        cut[5, 5, 2] += 50
        self.assertTrue(directional(cut, pts)[0]["hold"])

    def test_broken_exterior(self):
        m = self.m.copy()
        m[1, 4] = True
        cut, pts = query(m)
        detail, opinions = directional(cut, pts)
        self.assertTrue(detail["hold"])
        self.assertIsNone(opinions)

    def test_axis_symmetry(self):
        cut, pts = query(self.m)
        cut[0, 4, 2] += 20
        a = directional(cut, pts)[0]
        b = directional(cut.transpose(1, 0, 2),
                        plane().transpose(1, 0, 2)[self.m.T])[0]
        self.assertAlmostEqual(a["peak"], b["peak"])
        self.assertEqual(a["local_yx"], b["local_yx"][::-1])

    def test_bad_arrays(self):
        cut, pts = query(self.m)
        with self.assertRaises(ValueError):
            directional(cut, pts[:-1])
        with self.assertRaises(ValueError):
            directional(cut, pts * np.nan)
        cut[3, 3, 2] = 0
        with self.assertRaises(ValueError):
            directional(cut, pts)

    def test_block_as_unit(self):
        rows = [{"id": 1, "selectable": False}, {"id": 2, "selectable": True}]
        eligible(rows, [2])
        for ids in ([2, 1], [2, 2], [0], [1], [3], [], [True]):
            with self.assertRaises(ValueError):
                eligible(rows, ids)


if __name__ == "__main__":
    unittest.main()
