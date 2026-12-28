"""No-network checks of the CT Mend section gate. No empirical accuracy claims."""

import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vcsection as gate


class TestSection(unittest.TestCase):
    def setUp(self):
        y, x = np.mgrid[:3, :3]
        self.sheet = np.stack((x + 5, y + 8, 3 * y + 1), axis=-1).astype(float)
        self.mask = np.zeros((3, 3), bool)
        self.mask[1, 1] = True

    def test_identical(self):
        d = gate.compare(self.sheet, self.sheet, self.mask)
        self.assertEqual((d["planes"], d["max_xy"], d["above_limit_z"]), (7, 0.0, []))

    def test_parallel_disagreement(self):
        b = self.sheet + [0, 10.5, 0]
        for g, h in [(self.sheet, b), (b, self.sheet)]:
            d = gate.compare(g, h, self.mask)
            self.assertEqual(d["max_xy"], 10.5)
            self.assertEqual(d["above_limit_z"], list(range(1, 8)))

    def test_inclusive_limit(self):
        d = gate.compare(self.sheet, self.sheet + [0, 10, 0], self.mask)
        self.assertFalse(d["above_limit_z"])

    def test_one_sided(self):
        with self.assertRaisesRegex(ValueError, "one-sided"):
            gate.compare(self.sheet, self.sheet + [0, 0, 1], self.mask)

    def test_empty_planes(self):
        self.sheet[..., 2] = 1.5
        with self.assertRaisesRegex(ValueError, "Missing"):
            gate.compare(self.sheet, self.sheet, self.mask)

    def test_not_finite(self):
        with patch.object(gate.natural, "separation", return_value=(np.nan, [0, 1])):
            with self.assertRaisesRegex(ValueError, "Invalid"):
                gate.compare(self.sheet, self.sheet, self.mask)

    @staticmethod
    def fixture(over):
        y, x = np.mgrid[:7, :7]
        grid = np.stack((x + 5, y + 8, 3 * y + 10), axis=-1).astype(float)
        m = np.zeros((7, 7), bool)
        m[3, 3] = True
        cut = grid.copy()
        cut[m] = -1
        grid[m] += [0, 0, over]
        return cut, m, grid

    def test_direction_alone_blocks_even_with_matching_peer(self):
        cut, m, peer = self.fixture(20.125)
        row = gate.screen(cut, m, peer[m], peer, "pass")
        self.assertEqual(row["blocked_by"], ["directional"])
        self.assertEqual(row["max_xy"], 0)
        self.assertAlmostEqual(row["directional"]["peak"], 20.125)

    def test_exact_direction_limit_passes(self):
        cut, m, peer = self.fixture(20)
        row = gate.screen(cut, m, peer[m], peer, "pass")
        self.assertEqual(row["blocked_by"], [])
        self.assertNotIn("blocked", row)

    def test_coincident_holds_reported_separately(self):
        cut, m, peer = self.fixture(25)
        row = gate.screen(cut, m, peer[m], None, "missing CT")
        self.assertEqual(row["blocked_by"], ["directional", "gapfill"])

    def test_missing_anchor_blocks(self):
        cut, m, peer = self.fixture(0)
        m[3, 1:3] = True
        cut[m] = -1
        row = gate.screen(cut, m, peer[m], peer, "pass")
        self.assertEqual(row["blocked_by"], ["directional"])
        self.assertEqual(row["directional"]["reason"], "missing outer anchor")

    def test_source_mask_mismatch(self):
        cut, m, peer = self.fixture(0)
        m[1, 1] = True
        with self.assertRaisesRegex(ValueError, "cut"):
            gate.screen(cut, m, peer[m], peer, "pass")

    def test_duplicate_selection(self):
        with self.assertRaisesRegex(ValueError, "distinct"):
            gate.evaluate(None, None, None, [1, 1], "20250804134230", None)

    def test_all_ids_passed_together(self):
        with patch.object(gate, "prepare", return_value={}) as call:
            with patch.object(sys, "argv", ["vcsection", "m", "v", "r", "out",
                                           "--volume-id", "20250804134230",
                                           "--take", "25", "--take", "10"]):
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(gate.main(), 0)
            self.assertEqual(call.call_args.kwargs["ids"], [25, 10])

    def test_warning_stops_before_bridge(self):
        with tempfile.TemporaryDirectory() as root:
            p = Path(root)
            block = gate.NeedsReview({"rows": [{"id": 7, "above_limit_z": [1]}]})
            with patch.object(gate, "evaluate", side_effect=block):
                with patch.object(gate.bridge, "prepare") as handoff:
                    with self.assertRaises(gate.NeedsReview):
                        gate.prepare(p/"m", p/"v", p/"r", p/"out", [7], "20250804134230")
                    handoff.assert_not_called()
                    self.assertFalse((p/"out").exists())

    def test_gapfill_ct_recheck(self):
        with tempfile.TemporaryDirectory() as root:
            p = Path(root)
            (p/"0").mkdir()
            chunk = p/"0"/"1.2.3"
            chunk.write_bytes(b"initial")
            report = dict(input={}, review_manifest_sha256="", gapfill_inputs_sha256={
                chunk.name: gate.gm.mend.checksum(chunk)
            })
            (p/"manifest.sha256").write_bytes(b"seal")
            report["review_manifest_sha256"] = gate.gm.mend.checksum(p/"manifest.sha256")
            with patch.object(gate.gm, "verify"), patch.object(gate.gm, "identity", return_value={}):
                gate.unchanged(report, p, p, p)
                chunk.write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "changed"):
                    gate.unchanged(report, p, p, p)


if __name__ == "__main__":
    unittest.main()
