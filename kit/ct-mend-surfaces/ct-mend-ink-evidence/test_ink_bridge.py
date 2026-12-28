"""Synthetic and fixed-protocol checks. No model or annotated pixels needed."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import ink_bridge_sites as first
import ink_t2_sites as second
from ink_bridge_control import check
from ink_bridge_run import stage
from ink_bridge_score import pixel_tags, score_region, subsets


class InkTest(unittest.TestCase):
    def test_disjoint_masks(self):
        for source in (first, second):
            tags = source.masks()
            self.assertEqual(np.count_nonzero(tags), 633)
            self.assertEqual(len(source.sites()), 9)
            for r in source.sites():
                sub = tags[first.box(r, 4)]
                self.assertEqual(set(np.unique(sub)), {0, r["index"] + 1})
                self.assertTrue(np.all(sub[:4] == 0))

    def test_fixed_cores(self):
        a, b = pixel_tags(False), pixel_tags(True)
        self.assertEqual(np.count_nonzero(a), 253200)
        self.assertEqual(np.count_nonzero(b), 265814)
        self.assertEqual(set(np.unique(b)), set(range(10)))
        for k in range(1, 10):
            self.assertEqual(np.sum(a == k), 400 * np.sum(first.masks() == k))

    def test_disagree(self):
        sel = np.ones((2, 2), dtype=bool)
        intact = np.array([[0.5, 0.1], [0.15, 0.7]])
        variant = np.array([[0.49, 0.5], [0.3, 0.9]])
        table = {"intact": intact, "archive": intact, "variant": variant}
        row = score_region(sel, table, None)
        self.assertEqual(row["methods"]["variant"]["vs_intact"]["flips"], 2)
        self.assertIsNone(row["methods"]["variant"]["supervision"])
        active = sel.copy()
        active[0, 1] = False
        row = score_region(sel, table, (intact >= 0.5, active))
        self.assertEqual(row["supervised"], 3)
        v = row["methods"]["variant"]["supervision"]
        self.assertEqual((v["tp"], v["fp"], v["fn"], v["tn"]), (1, 0, 1, 1))
        self.assertAlmostEqual(v["f05"], 5 / 6)

    def test_empty(self):
        no = np.zeros((2, 2), dtype=bool)
        scores = {"intact": no.astype(float), "archive": no.astype(float)}
        row = score_region(no, scores, (no, no))
        self.assertIsNone(row["methods"]["archive"]["supervision"]["f05"])
        self.assertIsNone(row["methods"]["archive"]["vs_intact"]["mae"])

    def test_joint_gate(self):
        rows = [
            {
                "index": i,
                "allow": {"mend": i != 0, "vc": True, "gapfill": i != 1, "prior": True},
            }
            for i in range(4)
        ]
        s = subsets(rows)
        self.assertEqual(s["common"], [2, 3])
        self.assertEqual(s["mend_vc"], [1, 2, 3])

    def test_no_labels_in_worker(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            with self.assertRaisesRegex(ValueError, "Non-CT"):
                stage(p, ["PHerc0139/segments/fake/ink-labels"])
            self.assertFalse((p / "visible.npy").exists())

    def test_staged_grid_empty_masks(self):
        with patch(
            "ink_bridge_sites.mend.read_mesh",
            return_value=(np.ones((291, 262, 3), dtype="f"), None),
        ):
            masked = first.masked()
        self.assertTrue((masked[first.masks() > 0] == -1).all())
        self.assertTrue((masked[first.masks() == 0] == 1).all())

    def test_bad_protocol_stops_audit(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            (path / "reports").mkdir()
            (path / "reports/implementation.sha256").write_text("edited")
            with self.assertRaisesRegex(ValueError, "Unregistered"):
                check(path, False)
