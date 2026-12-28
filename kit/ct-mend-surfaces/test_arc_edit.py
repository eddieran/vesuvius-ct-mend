"""Local L0 export controls using the original kit's temporary synthetic CT."""

import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import arc_edit as edit
import test_grid_mend


class ArcEdit(unittest.TestCase):
    def setUp(self):
        fixture = test_grid_mend.SelectionTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        self.src, self.volume, self.review = fixture.src, fixture.volume, fixture.out
        self.dest = fixture.root / "arc-test.tifxyz"
        y, x = np.mgrid[:10, :16] * 20 + 42
        self.grid = np.stack([x, y, np.full_like(x, 65)], -1).astype("f")
        self.grid[4:6, 4:6] = self.grid[4:6, 10:12] = -1
        for i, c in enumerate("xyz"):
            Image.fromarray(self.grid[..., i]).save(self.src / (c + ".tif"))
        self.scale = [float(np.float32(0.05))] * 2
        meta = self.src / "meta.json"
        meta.write_text(
            json.dumps(
                dict(
                    json.loads(meta.read_text()), scale=self.scale, uuid="source.tifxyz"
                )
            )
        )
        fixture.plan()

    def compose(self, ids, dest=None):
        return edit.compose(self.src, self.volume, self.review, dest or self.dest, ids)

    def test_multiple_and_immutable_input(self):
        self.assertEqual(edit.eligible(self.src, self.review), [1, 2])
        stats = self.compose([2, 1])
        output, meta = edit.gm.read_grid(self.dest)
        self.assertEqual((meta["uuid"], meta["scale"]), (self.dest.name, self.scale))
        self.assertEqual(stats, json.loads((self.dest / "repair.json").read_bytes()))
        self.assertEqual(stats["ids"], [1, 2])
        self.assertEqual(stats["nodes"], 8)
        keep = self.grid[..., 0] >= 0
        self.assertEqual(output[keep].tobytes(), self.grid[keep].tobytes())
        self.assertTrue((output[~keep] > 0).all())
        self.assertEqual(edit.gm.read_grid(self.src)[0].tobytes(), self.grid.tobytes())
        with self.assertRaises(FileExistsError):
            self.compose([1])

    def test_single_fallback(self):
        with patch("arc_adjust.refine", return_value=None):
            stats = self.compose([2])
        self.assertEqual(stats["fallback_ids"], [2])
        a, _ = edit.gm.read_grid(self.dest)
        expected = np.load(self.review / "proposal-002.npy", allow_pickle=False)
        self.assertEqual(a[4:6, 10:12].tobytes(), expected.tobytes())
        self.assertTrue((a[4:6, 4:6] == -1).all())

    def test_float32_movement_bound(self):
        def near_limit(grid, old, accepted):
            proposal = old + np.array([1.0, 1.0, 0.0]) * (np.sqrt(8.0) - 1e-9)
            return proposal, {"accepted": accepted, "alert": False, "fallback": []}, {}

        with patch.object(edit, "adjust", near_limit):
            stats = self.compose([1])
        self.assertEqual(stats["rows"][0]["fallback"], ["float32 displacement"])
        self.assertEqual(stats["rows"][0]["max_move"], 0)

    def test_selection_and_paths(self):
        for ids in ([], [0], [1, 1], [True], [3]):
            with self.assertRaises(ValueError):
                self.compose(ids)
        for folder in (self.src, self.volume, self.review):
            with self.assertRaises(ValueError):
                self.compose([1], folder / self.dest.name)
        with self.assertRaises(ValueError):
            self.compose([1], self.dest.with_suffix(".txt"))
        with self.assertRaisesRegex(ValueError, "UUID"):
            self.compose([1], self.dest.parent / "source.tifxyz")
        self.assertFalse(self.dest.exists())

    def test_alert_and_outer_ring(self):
        with patch.object(
            edit.spring_review,
            "assess",
            return_value={"converged": True, "peak": 11, "legacy_warn": False},
        ):
            self.assertEqual(edit.eligible(self.src, self.review), [])
            with self.assertRaises(ValueError):
                self.compose([1])
        self.grid[0, 0] = -1
        self.assertIsNone(edit._window(self.grid, [4, 4]))
        self.assertIsNone(edit._window(self.grid[1:], [3, 4]))

    def test_changed_ct_and_review(self):
        path = self.volume / "0/0.0.0"
        path.write_bytes(b"\xff" + path.read_bytes()[1:])
        with self.assertRaises(ValueError):
            self.compose([1])
        (self.review / "proposal-001.npy").write_bytes(b"bad")
        with self.assertRaises(ValueError):
            self.compose([1])
        self.assertFalse(self.dest.exists())
        self.assertFalse(list(self.dest.parent.glob(".arc-*")))


if __name__ == "__main__":
    unittest.main()
