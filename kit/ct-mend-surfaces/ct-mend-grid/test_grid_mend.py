"""Two synthetic holes in a planar raster, no cached data or external model."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

import grid_mend as gm


class SelectionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src = self.root / "a-on-20250820143440-test.tifxyz"
        self.volume = self.root / "20250820143440-ct.zarr"
        self.out = self.root / "review"
        self.dest = self.root / "candidate"
        self.scale = [0.05421589066481353] * 2
        self.src.mkdir()
        y, x = np.mgrid[0:9, 0:16] * 18.5 + 54
        self.grid = np.stack((x, y, np.full_like(x, 65)), axis=-1).astype("f")
        self.grid[3:5, 3:5] = -1
        self.grid[3:5, 10:12] = -1
        for i, c in enumerate("xyz"):
            Image.fromarray(self.grid[..., i]).save(self.src / (c + ".tif"))
        gm.save(
            self.src / "meta.json",
            {"type": "seg", "format": "tifxyz", "scale": self.scale, "uuid": "src"},
        )
        layer = self.volume / "0"
        layer.mkdir(parents=True)
        gm.save(
            self.volume / ".zattrs",
            {"multiscales": [{"axes": list("zyx"), "datasets": [{"path": "0"}]}]},
        )
        gm.save(
            layer / ".zarray",
            {
                "shape": [128, 256, 384],
                "chunks": [128] * 3,
                "dimension_separator": ".",
                "zarr_format": 2,
                "dtype": "|u1",
                "order": "C",
                "compressor": None,
                "filters": None,
            },
        )
        z = np.arange(128)
        tile = np.broadcast_to(
            (32 + 125 * np.exp(-(((z - 65) / 4) ** 2)))[:, None, None].astype("u1"),
            (128, 128, 128),
        )
        for y, x in np.ndindex(2, 3):
            tile.tofile(layer / f"0.{y}.{x}")

    def plan(self, *args):
        return gm.plan(self.src, self.volume, self.out, *args)

    def combine(self, ids):
        return gm.compose(self.src, self.volume, self.out, self.dest, ids)

    def test_subset_only(self):
        rep = self.plan()
        self.assertEqual([r["accepted"] for r in rep["rows"]], [True, True])
        target = self.combine([2])
        result, meta = gm.read_grid(target)
        self.assertEqual(meta["scale"], self.scale)
        self.assertTrue((result[3:5, 3:5] == -1).all())
        fixed = np.ones(self.grid.shape[:2], bool)
        fixed[3:5, 10:12] = False
        self.assertEqual(result[fixed].tobytes(), self.grid[fixed].tobytes())
        self.assertTrue((result[~fixed] > 0).all())
        self.assertEqual(gm.read_grid(self.src)[0].tobytes(), self.grid.tobytes())
        with self.assertRaises(FileExistsError):
            self.combine([1])

    def test_merged_grid(self):
        self.plan()
        target = self.combine([2, 1])
        result, _ = gm.read_grid(target)
        self.assertTrue((result > 0).all())
        self.assertEqual(json.loads((target / "repair.json").read_text())["nodes"], 8)

    def test_no_duplicate(self):
        with self.assertRaises(ValueError):
            self.plan([[3, 3], [4, 4]])
        self.plan()
        for ids in ([], [1, 1], [0], [3]):
            with self.assertRaises(ValueError):
                self.combine(ids)
        with self.assertRaises(ValueError):
            gm.plan(self.src, self.volume, self.src / "out")

    def test_missing_records_and_rejection(self):
        (self.volume / "0/0.0.0").rename(self.root / "withheld")
        rep = self.plan()
        self.assertIn("0.0.0", rep["missing"])
        self.assertFalse(rep["rows"][0]["accepted"])
        self.assertTrue(rep["rows"][1]["accepted"])
        with self.assertRaises(ValueError):
            self.combine([1])
        self.assertFalse(self.dest.exists())

    def test_corruption(self):
        self.plan()
        (self.out / "proposal-001.npy").write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "Changed review"):
            self.combine([1])

    def test_modified_tile_without_modified_rays(self):
        self.plan()
        p = self.volume / "0/0.0.0"
        data = p.read_bytes()
        p.write_bytes(bytes([0]) + data[1:])
        with self.assertRaisesRegex(ValueError, "Changed CT"):
            self.combine([1])

    def test_wrong_scan(self):
        wrong = self.root / "20270101121212-not-this-scan"
        self.volume.rename(wrong)
        with self.assertRaisesRegex(ValueError, "different volume"):
            gm.plan(self.src, wrong, self.out)

    def test_outside_seed_is_site_local(self):
        solver = gm.ct_mend.solve

        def fail_first(cut, ct, lo):
            if lo[-1] < 100:
                raise ValueError("Insufficient CT around curved seed")
            return solver(cut, ct, lo)

        with patch.object(gm.ct_mend, "solve", fail_first):
            rows = self.plan()["rows"]
        self.assertIn("unsupported", rows[0])
        self.assertTrue(rows[1]["accepted"])
