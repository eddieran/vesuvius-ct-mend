"""Unit tests. Faked object commands exercise the contract, not VC3D itself."""

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vcbridge as bridge

VOLUME = "20250804134230"
ZARR = Path(VOLUME + "-test.zarr")
COORDS = {"volume_uuid": VOLUME, "scale_factor": 1}
ID = "0555f0ac-ca22-5308-a7d3-a480c998b533"


class TestVCBridge(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        self.src = self.work / "surface.tifxyz"
        self.src.mkdir()
        self.grid = np.arange(1, 9 * 12 * 3 + 1, dtype="f").reshape(9, 12, 3)
        self.meta = dict(
            format="tifxyz", type="seg", uuid=ID, scale=[0.05, 0.05], coordinates=COORDS
        )
        self.write(self.src, self.grid, self.meta)
        self.before = self.grid.copy()
        self.before[3:5, 6:8] = -1
        self.rows = [{"id": 2, "at": [3, 6], "nodes": 4}]
        np.save(self.work / "proposal-002.npy", self.grid[3:5, 6:8].reshape(-1, 3))

    @staticmethod
    def write(folder, grid, meta):
        (folder / "meta.json").write_text(json.dumps(meta))
        for i, name in enumerate("xyz"):
            Image.fromarray(grid[..., i]).save(folder / (name + ".tif"))

    def test_explicit_frame(self):
        self.assertEqual(bridge.frame(ZARR, VOLUME, {}), COORDS)
        self.assertEqual(bridge.frame(ZARR, VOLUME, self.meta), COORDS)
        with self.assertRaises(ValueError):
            bridge.frame(ZARR, "20260309142202", {})

    def test_invalid_frame(self):
        for extra in [
            {"scale_factor": 0.5}, {"volume_uuid": "other"},
            {"coordinates": {"scale_factor": True}}, {"coordinates": {"depth": 3}},
            {"coordinate_binding": {}},
        ]:
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                bridge.frame(ZARR, VOLUME, extra)

    def test_focus_is_a_real_vertex(self):
        site, = bridge.validate_changes(self.before, self.grid, self.rows, self.work)
        rc = tuple(site["grid_rc"])
        self.assertEqual(site["focus_xyz"], self.grid[rc].tolist())
        self.assertTrue((self.before[rc] == -1).all())

    def test_existing_vertex_moved(self):
        self.grid[1, 1] += 1
        with self.assertRaisesRegex(ValueError, "outside"):
            bridge.validate_changes(self.before, self.grid, self.rows, self.work)

    def test_patch_modified(self):
        self.grid[3, 7] += 1
        with self.assertRaisesRegex(ValueError, "reviewed"):
            bridge.validate_changes(self.before, self.grid, self.rows, self.work)

    def test_duplicate_hole(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            bridge.validate_changes(self.before, self.grid, self.rows * 2, self.work)

    def test_identity_change(self):
        bridge.check_surface(self.src, self.grid, self.meta)
        with self.assertRaisesRegex(ValueError, "Identity"):
            bridge.check_surface(self.src, self.grid, dict(self.meta, uuid="bad"))

    def test_existing_destination_protected(self):
        with self.assertRaises(FileExistsError):
            bridge.prepare(self.src, ZARR, self.work / "review", self.src, [1], VOLUME)

    def run_store(self):
        bridge.object_store(self.work, self.work, self.src, self.grid, self.meta)

    @patch("vcbridge.subprocess.run")
    def test_existing_database_protected(self, run):
        (self.work / "review.vcobj").touch()
        with self.assertRaises(FileExistsError):
            self.run_store()
        run.assert_not_called()

    @patch("vcbridge.subprocess.run")
    def test_ingest_report_required(self, run):
        run.return_value.stdout = "1 ingested, 1 problems"
        with self.assertRaisesRegex(ValueError, "clean surface"):
            self.run_store()
        self.assertEqual(run.call_count, 1)

    def fake_cli(self, cmd, **kwargs):
        self.assertTrue(kwargs["check"])
        if cmd[0].name == "vc_object_ingest":
            self.assertEqual(cmd[cmd.index("--volume-uuid") + 1], VOLUME)
            self.assertEqual(cmd[cmd.index("--scale-factor") + 1], "1")
            cmd[cmd.index("--db") + 1].touch(exist_ok=False)
            return subprocess.CompletedProcess(cmd, 0, stdout="1 ingested, 0 problems\n")
        self.assertEqual(cmd[0].name, "vc_object_export")
        self.assertEqual(cmd[cmd.index("--uuid") + 1], ID)
        self.assertIn("--valid-only", cmd)
        shutil.copytree(self.src, cmd[cmd.index("--output") + 1])
        return subprocess.CompletedProcess(cmd, 0)

    def test_store_roundtrip_contract(self):
        with patch("vcbridge.subprocess.run", self.fake_cli):
            self.run_store()

    def test_store_roundtrip_corruption(self):
        self.grid[0, 2] += 10  # source on disk is now different from expected
        with patch("vcbridge.subprocess.run", self.fake_cli), self.assertRaises(ValueError):
            self.run_store()


if __name__ == "__main__":
    unittest.main()
