"""Small offline fixtures with real TIFXYZ, raw CT interpolation and mock scores."""

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ink_window as iw


class InkWindowTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        p = self.root = Path(tmp.name)
        self.vol = p / "scan.zarr"
        self.mesh = p / "test.tifxyz"
        self.model = p / "seed42.pth"
        self.model.write_bytes(b"fixture")
        self.out = p / "result"
        self.chunk = self.vol / "0/0/0/0"
        self.chunk.parent.mkdir(parents=True)
        self.chunk.write_bytes(bytes([97]) * 128**3)
        iw.gm.save(
            self.vol / ".zattrs",
            {"multiscales": [{"axes": ["z", "y", "x"], "datasets": [{"path": "0"}]}]},
        )
        iw.gm.save(
            self.vol / "0/.zarray",
            {
                "shape": [128] * 3,
                "chunks": [128] * 3,
                "dtype": "|u1",
                "order": "C",
                "filters": None,
                "compressor": None,
                "zarr_format": 2,
                "dimension_separator": "/",
            },
        )
        y, x = np.mgrid[:21, :21]
        self.grid = np.stack((10 + 3 * x, 10 + 3 * y, 70 + 0 * y), -1).astype("f")
        self.details = {
            "input": {
                "volume": self.vol.name,
                "headers": {k: iw.sha(self.vol / k) for k in (".zattrs", "0/.zarray")},
            },
            "tile_sha256": {"0/0/0": iw.sha(self.chunk)},
        }
        self.enterContext(patch.object(iw, "MODEL_SHA", iw.sha(self.model)))
        single = np.zeros((128, 128), "f")
        single[0, :3] = [0.5, 0.1, 1]
        self.mock = self.enterContext(
            patch.object(iw, "_predict", return_value=(single, single[:, ::-1].copy()))
        )

    def execute(self, scale=0.05):
        iw.gm.export_grid(self.mesh, self.grid, [scale] * 2, self.details)
        return iw.run(self.mesh, self.vol, self.model, self.out, (128, 128))

    def test_recompute_and_local_manifest(self):
        report = self.execute()
        self.assertEqual(report["center_node_yx"], [10, 10])
        self.assertEqual(report["repair_blocks_verified"], 1)
        self.assertEqual((report["flips"], report["lost"], report["extra"]), (4, 2, 2))
        self.assertNotIn(str(self.root), json.dumps(report))
        self.assertEqual(json.loads((self.out / "report.json").read_text()), report)
        stack = np.load(self.out / "stack.npy", allow_pickle=False)
        self.assertEqual(stack.shape, (28, 256, 256))
        self.assertTrue((stack == 97).all())
        for name, values in (
            ("flips", [127, 0, 127]),
            ("coverage", [127, 0, 127]),
            ("single", [128, 26, 255]),
        ):
            with Image.open(self.out / f"{name}.png") as im:
                self.assertEqual(im.size, (128, 128))
                self.assertEqual(np.asarray(im)[0, :3].tolist(), values)
        seal = self.out / "manifest.sha256"
        self.assertEqual(
            seal.read_text(),
            "".join(
                f"{iw.sha(p)}  {p.name}\n"
                for p in sorted(self.out.iterdir())
                if p != seal
            ),
        )

    def test_no_overwrite_or_nested_destination(self):
        for out, exc in (
            (self.root, FileExistsError),
            (self.mesh / "new", ValueError),
            (self.vol / "new", ValueError),
        ):
            with self.assertRaises(exc):
                iw.run(self.mesh, self.vol, self.model, out, (128, 128))
        self.mock.assert_not_called()

    def test_missing_block(self):
        self.chunk.unlink()
        with self.assertRaises(FileNotFoundError):
            self.execute()
        self.assertFalse(self.out.exists())
        self.mock.assert_not_called()

    def test_changed_registered_block(self):
        self.chunk.write_bytes(bytes(128**3))
        with self.assertRaisesRegex(ValueError, "differs"):
            self.execute()
        self.mock.assert_not_called()

    def test_wrong_target(self):
        self.details["input"]["volume"] = "another.zarr"
        with self.assertRaisesRegex(ValueError, "different CT"):
            self.execute()

    def test_wrong_pitch(self):
        with self.assertRaisesRegex(ValueError, ".05"):
            self.execute(0.048780741975823265)

    def test_unsupported_origin_and_missing_mesh_point(self):
        for yx in ((0, 128), (128, 129), (128, 256)):
            with self.assertRaises(ValueError):
                iw._window(self.grid, yx)
        self.grid[2, 2] = -1
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            self.execute()

    def test_model_identity(self):
        self.model.write_bytes(b"different")
        with self.assertRaisesRegex(ValueError, "weights"):
            self.execute()
        self.mock.assert_not_called()

    def test_sample_in_last_chunk_padding(self):
        self.grid[..., 2] = 120
        with self.assertRaisesRegex(ValueError, "outside"):
            self.execute()
        self.mock.assert_not_called()


if __name__ == "__main__":
    unittest.main()
