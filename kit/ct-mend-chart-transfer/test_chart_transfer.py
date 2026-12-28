"""Synthetic geometry, inverse field and metadata-only Zarr v2 fixture."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import chart_transfer as ct


class TransferTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.src = root / "tifxyz_original"
        self.src.mkdir()
        self.dst = root / "new.tifxyz"
        self.vol = root / "20251211183505-2.399um-demo.zarr"
        (self.vol / "0").mkdir(parents=True)
        level = {
            "path": "0",
            "coordinateTransformations": [{"type": "scale", "scale": [1] * 3}],
        }
        (self.vol / ".zattrs").write_text(
            json.dumps(
                {
                    "multiscales": [
                        {"axes": [{"name": a} for a in "zyx"], "datasets": [level]}
                    ]
                }
            )
        )
        self.header = self.vol / "0/.zarray"
        self.header.write_text(
            json.dumps(
                {
                    "shape": [100, 110, 120],
                    "chunks": [128] * 3,
                    "zarr_format": 2,
                    "order": "C",
                    "dtype": "|u1",
                    "compressor": None,
                    "filters": None,
                }
            )
        )
        self.grid = np.array([[[1, 2, 3], [-1] * 3], [[2, 3, 4], [4, 3, 2]]], dtype="f")
        for i, name in enumerate(ct.FILES[1:]):
            Image.fromarray(self.grid[..., i]).save(self.src / name)
        (self.src / "meta.json").write_text(
            json.dumps(
                {
                    "type": "seg",
                    "format": "tifxyz",
                    "uuid": "old",
                    "scale": [0.05, 0.05],
                }
            )
        )
        self.lock = root / "manifest.sha256"
        self.lock.write_text(
            "".join(f"{ct.sha(self.src / n)}  {self.src.name}/{n}\n" for n in ct.FILES)
        )
        pts = np.eye(4, 3).tolist()
        inverse = {
            "centre": [0] * 3,
            "scale": 2,
            "control_points": pts,
            "weights": [[0] * 3] * 3 + [[1, 0, 0]],
            "affine": [[0, 1, 0]] + [[0] * 3] * 3,
        }
        self.fit = root / "20251211183505-to-20231117143551-r2/fit/transform.json"
        self.fit.parent.mkdir(parents=True)
        self.fit.write_text(
            json.dumps(
                {
                    "schema_version": "1.3.0",
                    "fixed_volume": "20231117143551-7.910um-test.zarr",
                    "fit": {"model": "affine12", "landmark_pairs": 4},
                    "fixed_landmarks": pts,
                    "moving_landmarks": pts,
                    "deformation": dict(
                        **inverse,
                        model="thin-plate-spline",
                        kernel="-r",
                        inverse=inverse,
                    ),
                    "transformation_matrix": [
                        [0.5, 0, 0, -5],
                        [0, 0.5, 0, 0],
                        [0, 0, 0.5, 0],
                    ],
                }
            )
        )
        self.kw = {
            "from_id": "20231117143551",
            "to_id": "20251211183505",
            "source_um": 7.91,
            "target_um": 2.399,
            "sha256": ct.sha(self.fit),
            "source_manifest": self.lock,
        }

    def transfer(self, **kw):
        return ct.transfer(self.src, self.vol, self.fit, self.dst, **{**self.kw, **kw})

    def test_isolated_cli(self):
        cmd = [
            sys.executable,
            "-I",
            "-B",
            ct.__file__,
            self.src,
            self.vol,
            self.fit,
            self.dst,
        ]
        for k, v in self.kw.items():
            cmd.extend(["--" + k.replace("_", "-"), str(v)])
        report = json.loads(subprocess.check_output(cmd))
        grid, mask, meta = ct.read_grid(self.dst)
        self.assertEqual({p.name for p in self.dst.iterdir()}, set(ct.FILES))
        self.assertEqual(
            report["files_sha256"], {n: ct.sha(self.dst / n) for n in ct.FILES}
        )
        self.assertEqual(meta["scale"], [0.05 * 2.399 / 7.91] * 2)
        self.assertEqual(meta["uuid"], self.dst.name)
        np.testing.assert_array_equal(mask, self.grid[..., 0] >= 0)
        x = self.grid[mask].astype(float)
        expected = 2 * x + [10, 1, 0]
        expected[:, 0] -= np.linalg.norm(x, axis=1) / 2
        np.testing.assert_array_equal(grid[mask], expected.astype("f"))
        np.testing.assert_array_equal(ct.read_grid(self.src)[0], self.grid)
        with self.assertRaises(FileExistsError):
            self.transfer()

    def test_identity(self):
        for kw in (
            {"source_manifest": None},
            {"from_id": self.kw["to_id"]},
            {"to_id": "20250101000000"},
            {"source_um": 8},
            {"target_um": 2},
            {"sha256": "0" * 64},
        ):
            with self.assertRaises(ValueError):
                self.transfer(**kw)
        result = self.transfer(source_manifest=None, allow_unidentified_source=True)
        self.assertIn("unverified", result["warning"])

    def test_registration_direction(self):
        detached = self.fit.parents[2] / "transform.json"
        self.fit.rename(detached)
        self.fit = detached
        with self.assertRaisesRegex(ValueError, "registration directory"):
            self.transfer()
        wrong = (
            detached.parent / "20240101000000-to-20231117143551-r2" / "transform.json"
        )
        wrong.parent.mkdir()
        self.fit.rename(wrong)
        self.fit = wrong
        with self.assertRaisesRegex(ValueError, "registration path"):
            self.transfer()
        self.assertFalse(self.dst.exists())

    def test_reject_bad_grid(self):
        self.grid[1, 0, 0] = -1
        Image.fromarray(self.grid[..., 0]).save(self.src / "x.tif")
        with self.assertRaisesRegex(ValueError, "manifest"):
            self.transfer()
        with self.assertRaisesRegex(ValueError, "vertices"):
            self.transfer(source_manifest=None, allow_unidentified_source=True)
        self.assertFalse(self.dst.exists())

    def test_reject_bad_model_and_extent(self):
        fit = json.loads(self.fit.read_text())
        fit["deformation"]["inverse"]["weights"] = []
        self.fit.write_text(json.dumps(fit))
        with self.assertRaises(ValueError):
            self.transfer(sha256=ct.sha(self.fit))
        self.header.write_text("{}")
        with self.assertRaises((ValueError, KeyError)):
            self.transfer(sha256=ct.sha(self.fit))
        self.assertFalse(self.dst.exists())


if __name__ == "__main__":
    unittest.main()
