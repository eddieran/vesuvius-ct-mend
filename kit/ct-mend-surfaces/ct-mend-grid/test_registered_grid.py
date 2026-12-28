"""Portable TIFXYZ interchange checks with an optional pinned native reader."""

import hashlib
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from registered_grid import export_grid, read_grid

QA = Path(__file__).resolve().parent / "outputs" / "qa" / "grid-io"
READER = QA.parent / "vc-compat" / "reader"
READER_SHA256 = "f04fd52fb76245dbff11c375716664f1a73f3ed4f4bcbf16b3dbc733662a491d"
SCALES = (0.05, 0.05000000074505806, 0.048780741975823265, 0.05421589066481353)


def native_copy(folder):
    """Use the local vcr::tifxyz::Reader on a disposable QA copy only."""
    if not folder.resolve().is_relative_to(QA.resolve()):
        raise ValueError("Native reader needs an isolated copy under grid-io")
    if hashlib.sha256(READER.read_bytes()).hexdigest() != READER_SHA256:
        raise ValueError("Unexpected local reader binary")
    raw = subprocess.check_output(
        [str(READER), str(folder)],
        env={"HOME": str(folder.parent), "TMPDIR": str(folder.parent)},
        stderr=subprocess.PIPE,
        timeout=30,
    )
    header, _, data = raw.partition(b"\n")
    info = json.loads(header)
    h, w = info["shape"]
    if len(data) != 13 * h * w:
        raise ValueError("Unexpected native XYZ or validity length")
    xyz = np.frombuffer(data, "<f4", count=3 * h * w).reshape(h, w, 3)
    valid = np.frombuffer(data, "u1", offset=xyz.nbytes).reshape(h, w)
    return info, xyz, valid


class GridTests(unittest.TestCase):
    def setUp(self):
        QA.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=QA)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.dest = self.root / "review.tifxyz"
        self.grid = np.arange(6 * 7 * 3, dtype=np.float32).reshape(6, 7, 3) / 8
        self.grid[0, 1] = self.grid[2, 3] = -1
        self.scale = [0.05, 0.05]
        self.meta = {"format": "tifxyz", "type": "seg", "scale": self.scale}
        self.src = self.root / "source.tifxyz"
        self.src.mkdir()
        for k, axis in enumerate("xyz"):
            Image.fromarray(self.grid[..., k]).save(self.src / (axis + ".tif"))
        (self.src / "meta.json").write_text(json.dumps(self.meta))

    def test_roundtrip_precision_bbox_checksum(self):
        self.assertEqual(read_grid(self.src)[1], self.meta)
        for i, value in enumerate(SCALES):
            dest = self.root / str(i)
            details = {"method": "synthetic", "n": 2}
            scale = [value, value]
            export_grid(dest, self.grid.astype(np.float64), scale, details)
            grid, meta = read_grid(dest)
            self.assertEqual(grid.dtype, np.float32)
            self.assertEqual(grid.tobytes(), self.grid.tobytes())
            self.assertEqual(meta["scale"], scale)
            self.assertEqual(meta["uuid"], dest.name)
            self.assertEqual(
                meta["bbox"], [self.grid[0, 0].tolist(), self.grid[-1, -1].tolist()]
            )
            self.assertEqual(json.loads((dest / "repair.json").read_text()), details)
            manifest = (dest / "repair.sha256").read_text().splitlines()
            files = ["meta.json", "repair.json", "x.tif", "y.tif", "z.tif"]
            self.assertEqual(
                manifest,
                [
                    hashlib.sha256((dest / f).read_bytes()).hexdigest() + "  " + f
                    for f in files
                ],
            )

    def test_unregistered_scales_both_directions(self):
        neighbor = float(np.nextafter(np.float32(0.05), np.float32(1)))
        for bad in (
            None, 0.05, ["0.05"] * 2, [0.05], [0.05, SCALES[2]],
            [np.nan] * 2, [np.inf] * 2, [neighbor] * 2, [0.051] * 2,
        ):
            with self.subTest(scale=bad):
                (self.src / "meta.json").write_text(json.dumps(dict(self.meta, scale=bad)))
                with self.assertRaises(ValueError):
                    read_grid(self.src)
                with self.assertRaises(ValueError):
                    export_grid(self.dest, self.grid, bad, {})
                self.assertFalse(self.dest.exists())

    def test_no_silent_mask_or_channel_loss(self):
        for name in ("Mask.TIF", "growth_exclusions.json", "other.tiff", "repair.json"):
            with self.subTest(extra=name):
                extra = self.src / name
                extra.write_bytes(b"")
                with self.assertRaises(ValueError):
                    read_grid(self.src)
                extra.unlink()
        for patch_meta in (
            {"MASK": None}, {"growth_exclusions": []}, {"format": "bad"}, {"type": "vol"},
        ):
            (self.src / "meta.json").write_text(json.dumps(self.meta | patch_meta))
            with self.assertRaises(ValueError):
                read_grid(self.src)

    def test_input_bounds_and_stale_metadata(self):
        path = self.src / "meta.json"
        for box in ([], [[0] * 3, [np.inf] * 3], [[5] * 3, [2] * 3], None):
            path.write_text(json.dumps(dict(self.meta, bbox=box)))
            with self.assertRaises(ValueError):
                read_grid(self.src)
        stale = dict(self.meta, bbox=[[100] * 3, [101] * 3], area_vx2=1, uuid="old")
        path.write_text(json.dumps(stale))
        grid, source = read_grid(self.src)
        self.assertEqual(source, stale)
        export_grid(self.dest, grid, source["scale"], {})
        _, meta = read_grid(self.dest)
        self.assertNotIn("area_vx2", meta)
        self.assertEqual(meta["bbox"][0], [0, 0.125, 0.25])
        self.assertEqual(meta["uuid"], self.dest.name)

    def test_tiff_layout(self):
        x = self.grid[..., 0]
        path = self.src / "x.tif"
        for plane, options in (
            (x.astype("uint8"), {}),
            (x[:-1], {}),
            (x, {"tiffinfo": {274: 2}}),
            (x, {"save_all": True, "append_images": [Image.fromarray(x)]}),
        ):
            Image.fromarray(plane).save(path, **options)
            with self.assertRaises(ValueError):
                read_grid(self.src)

    def test_no_ambiguous_vertices(self):
        for point in [
            (0, 0, 0), (3, 4, -1), (-2, -2, -2), (1, np.inf, 4), (-1, np.nan, -1)
        ]:
            with self.subTest(point=point):
                grid = self.grid.copy()
                grid[3, 3] = point
                for k, axis in enumerate("xyz"):
                    Image.fromarray(grid[..., k]).save(self.src / (axis + ".tif"))
                with self.assertRaises(ValueError):
                    read_grid(self.src)
                with self.assertRaises(ValueError):
                    export_grid(self.dest, grid, self.scale, {})

    def test_bad_array_or_lossy_output(self):
        for grid in (
            self.grid.astype(np.float64) + 1e-9, np.full((2, 2, 3), 1e100),
            -np.ones((2, 2, 3)), self.grid[:, :0], self.grid[..., :2],
            self.grid.astype(np.int32), np.ma.masked_less(self.grid, 1),
        ):
            with self.assertRaises(ValueError):
                export_grid(self.dest, grid, self.scale, {})
            self.assertFalse(self.dest.exists())

    def test_no_overwrite_or_partial_publication(self):
        with self.assertRaises(FileExistsError):
            export_grid(self.src, self.grid, self.scale, {})
        self.dest.symlink_to(self.root / "absent")
        with self.assertRaises(FileExistsError):
            export_grid(self.dest, self.grid, self.scale, {})
        self.dest.unlink()
        with self.assertRaises(ValueError):
            export_grid(self.dest, self.grid, self.scale, {"score": float("nan")})
        with patch("registered_grid.read_grid", return_value=(self.grid + 1, self.meta)):
            with self.assertRaises(ValueError):
                export_grid(self.dest, self.grid, self.scale, {})
        self.assertEqual(list(self.root.iterdir()), [self.src])

    def test_source_link_and_changed_repair(self):
        export_grid(self.dest, self.grid, self.scale, {})
        (self.dest / "repair.json").write_text('{"tampered":true}')
        with self.assertRaisesRegex(ValueError, "checksum"):
            read_grid(self.dest)
        x = self.src / "x.tif"
        x.unlink()
        x.symlink_to(self.dest / "x.tif")
        with self.assertRaises(ValueError):
            read_grid(self.src)

    @unittest.skipUnless(READER.is_file(), "Optional local VC3D reader unavailable")
    def test_native_reader(self):
        pairs = [[v, v] for v in SCALES] + [[SCALES[0], SCALES[1]]]
        for i, scale in enumerate(pairs):
            dest = self.root / str(i)
            export_grid(dest, self.grid, scale, {})
            info, xyz, valid = native_copy(dest)
            self.assertEqual(info["uuid"], dest.name)
            self.assertEqual(info["scale"], scale[::-1])
            self.assertEqual(info["shape"], list(self.grid.shape[:2]))
            self.assertEqual(xyz.tobytes(), self.grid.tobytes())
            np.testing.assert_array_equal(valid, self.grid[..., 0] >= 0)


if __name__ == "__main__":
    unittest.main()
