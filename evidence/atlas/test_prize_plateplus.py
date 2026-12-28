"""Regression and audit tests without CT downloads or label access."""

import copy
import unittest

import numpy as np

import prize_plateplus as plate
import prize_plateplus_check as audit


def sample(side=5, offset=0):
    y, x = np.mgrid[0:13, 0:13]
    g = np.stack((2 * x + 40, 2 * y + 30, 65 + 0.5 * x + 0.25 * y), axis=-1).astype(
        float
    )
    start = (13 - side) // 2
    m = np.zeros((13, 13), bool)
    m[start:-start, start:-start] = True
    g += np.asarray(offset)
    pred = {k: g[m].copy() for k in ("plate", "mend", "dense")}
    g[m] = -1
    tile = np.zeros((128,) * 3, np.uint8)
    return g, pred, tile, np.zeros(3)


class CorrectionTests(unittest.TestCase):
    def test_preserve_affine(self):
        for side in [3, 5]:
            case = sample(side)
            a = case[0].copy()
            x = plate.design(*case)
            self.assertEqual(x.shape, (side**2, 3, 16))
            np.testing.assert_allclose(x, 0, atol=1e-9)
            np.testing.assert_array_equal(a, case[0])

    def test_partial_hole(self):
        g, p, t, o = sample()
        g[6, 6] = 9
        with self.assertRaises(ValueError):
            plate.design(g, p, t, o)

    def test_collapsed_frame(self):
        g, p, t, o = sample()
        g[g >= 0] = 5
        p["plate"][:] = 5
        with self.assertRaises(ValueError):
            plate.design(g, p, t, o)

    def test_reject_nonfinite(self):
        g, p, t, o = sample()
        p["mend"][0, 1] = np.nan
        with self.assertRaises(ValueError):
            plate.design(g, p, t, o)
        with self.assertRaises(ValueError):
            plate.fit(np.full((1, 3, 1), np.inf), np.ones((1, 3)))

    def test_cap_length(self):
        ref = np.ones((9, 3))
        x = np.full((9, 3, 16), 25)
        for size in (12, 16):
            y = plate.improve(ref, x, np.ones(size))
            np.testing.assert_allclose(np.linalg.norm(y - ref, axis=1), 0.5)

    def test_ct_features_do_not_change_geometry(self):
        g, p, t, o = sample()
        x = plate.design(g, p, t, o)
        p["mend"][:, 0] += 0.5
        p["dense"][:, 0] += 0.05
        t[65:80, 38:48, 48:55] = 255
        y = plate.design(g, p, t, o)
        np.testing.assert_allclose(y[..., :12], x[..., :12], atol=1e-9)
        self.assertGreater(np.linalg.norm(y[..., 12:] - x[..., 12:]), 1)

    def test_local_origin(self):
        g, p, t, o = sample()
        t[65:80, 38:48, 48:55] = 255
        x = plate.design(g, p, t, o)
        shift = np.array([128, 256, 512])
        g, p, _, _ = sample(offset=shift)
        y = plate.design(g, p, t, shift[::-1])
        np.testing.assert_allclose(x, y, atol=1e-9)

    def test_solve_linear_map(self):
        x = np.random.default_rng(0).normal(size=(500, 3, 4))
        true = np.array([0.5, 0, -0.5, 1])
        y = x @ true
        np.testing.assert_allclose(plate.fit(x, y, ridge=0), true, atol=1e-9)


class AuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.doc = audit.load(audit.DOC / "plateplus.json")

    def test_table_roundtrip(self):
        for k, fn in [("development", audit.dev_totals), ("heldout", audit.summarize)]:
            self.assertEqual(self.doc[k]["summary"], fn(self.doc[k]["rows"]))

    def test_leakage_guard(self):
        rows = copy.deepcopy(self.doc["development"]["rows"])
        old = rows[0]["scroll"]
        for row in rows:
            if row["scroll"] == old:
                row["scroll"] = "PHerc0009A"
        with self.assertRaises(ValueError):
            audit.dev_totals(rows)

    def test_no_dropped_failures(self):
        rows = copy.deepcopy(self.doc["heldout"]["rows"])
        with self.assertRaises(ValueError):
            audit.summarize(rows[:-1])
        rows[0]["ss"].pop("plate")
        with self.assertRaises(ValueError):
            audit.summarize(rows)

    def test_detect_impossible_peak(self):
        rows = copy.deepcopy(self.doc["heldout"]["rows"])
        rows[1]["peak"]["mend"] = 10000
        with self.assertRaises(ValueError):
            audit.summarize(rows)


if __name__ == "__main__":
    unittest.main()
