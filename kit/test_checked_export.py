"""Synthetic tests of the complete elastic gate and the original CT replay."""

import json
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import checked_export as tool

import test_grid_mend

gm = tool.gm
spring = tool.spring_review


class CheckedExportTests(unittest.TestCase):
    def setUp(self):
        f = self.f = test_grid_mend.SelectionTests()
        self.addCleanup(f.doCleanups)
        f.setUp()
        self.paths = f.src, f.volume, f.out, f.dest

    def run_cli(self, *ids):
        return subprocess.run(
            [
                sys.executable,
                "-I",
                "-B",
                str(HERE / "checked_export.py"),
                *map(str, self.paths),
                "--take",
                *map(str, ids),
            ],
            capture_output=True,
            text=True,
            cwd=self.f.root,
            check=False,
        )

    def test_cli_local_id_and_unchanged_other_gap(self):
        f = self.f
        f.plan([[3, 10], [3, 3]])  # Deliberately reverse the default order.
        cmd = self.run_cli(1)
        self.assertEqual(cmd.returncode, 0, cmd.stderr)
        result = json.loads(cmd.stdout)
        self.assertTrue(result["ok"])
        self.assertEqual(result["ids"], [1])
        self.assertEqual(result["nodes"], 4)
        self.assertEqual(
            result["review_manifest_sha256"],
            gm.mend.checksum(f.out / "manifest.sha256"),
        )
        dest = Path(result["output"])
        self.assertEqual(dest.parent, f.dest)
        self.assertEqual(
            result["repair_manifest_sha256"], gm.mend.checksum(dest / "repair.sha256")
        )
        output, meta = gm.read_grid(dest)
        self.assertEqual(meta["scale"], f.scale)
        target = f.grid.copy()
        target[3:5, 10:12] = np.load(
            f.out / "proposal-001.npy", allow_pickle=False
        ).reshape(2, 2, 3)
        self.assertEqual(output.tobytes(), target.tobytes())
        self.assertEqual(gm.read_grid(f.src)[0].tobytes(), f.grid.tobytes())

    def test_full_check_catches_skipped_legacy_fit_before_any_write(self):
        f = self.f
        f.plan()

        def alternative(seed, mask):
            other = seed.astype(float)
            if np.mean(seed[..., 0]) > 160:
                other[mask] += [0, 0, 24]
            return other, True

        strain = spring.legacy.strain_mend
        with (
            patch.object(strain, "compression", return_value=0.0),
            patch.object(strain, "relaxed", alternative),
        ):
            report = spring.review(f.src, f.out)
            self.assertEqual(report["legacy_warn_ids"], [])
            self.assertEqual(report["additional_ids"], [2])
            with patch.object(spring.legacy, "export") as write:
                with self.assertRaisesRegex(ValueError, "2 failed"):
                    tool.export(*self.paths, [1, 2])
                write.assert_not_called()
            self.assertFalse(f.dest.exists())
            self.assertEqual(tool.export(*self.paths, [1])["ids"], [1])

    def test_nonconvergence_blocks_even_at_low_disagreement(self):
        self.f.plan()
        with (
            patch.object(
                spring.legacy.strain_mend, "relaxed", lambda seed, mask: (seed, False)
            ),
            self.assertRaisesRegex(ValueError, "elastic"),
        ):
            tool.export(*self.paths, [1])
        self.assertFalse(self.f.dest.exists())

    def test_original_refusal_blocks_a_mixed_batch(self):
        solver = gm.ct_mend.solve

        def refuse(cut, ct, lo):
            result, data, aux = solver(cut, ct, lo)
            if lo[-1] < 100:
                data["accepted"] = False
                data["risk"]["reject"].append("fixture refusal")
            return result, data, aux

        with patch.object(gm.ct_mend, "solve", refuse):
            self.f.plan()
        with self.assertRaisesRegex(ValueError, "refused"):
            tool.export(*self.paths, [2, 1])
        self.assertFalse(self.f.dest.exists())

    def test_unsupported_cli_error(self):
        f = self.f
        (f.volume / "0/0.0.0").unlink()
        f.plan()
        cmd = self.run_cli(1)
        self.assertNotEqual(cmd.returncode, 0)
        self.assertFalse(json.loads(cmd.stderr)["ok"])
        self.assertFalse(f.dest.exists())

    def test_local_ids_and_destination_protection(self):
        self.f.plan()
        for ids in ([], [1, 1], [0], [-1], [1, 3], [True]):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                tool.export(*self.paths, ids)
        for root in self.paths[:3]:
            with self.assertRaises(ValueError):
                tool.export(*self.paths[:3], root / "nested", [1])
        self.assertFalse(self.f.dest.exists())
        self.f.dest.mkdir()
        with self.assertRaises(FileExistsError):
            tool.export(*self.paths, [1])
        self.assertFalse(list(self.f.dest.iterdir()))

    def test_review_digest_and_changed_ct(self):
        f = self.f
        f.plan()
        with self.assertRaisesRegex(ValueError, "manifest SHA"):
            tool.export(*self.paths, [1], review_sha256="0" * 64)
        path = f.volume / "0/0.0.0"
        path.write_bytes(b"\xff" + path.read_bytes()[1:])
        with self.assertRaisesRegex(ValueError, "Changed CT"):
            tool.export(*self.paths, [1])
        (f.out / "proposal-001.npy").write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "Changed review"):
            tool.export(*self.paths, [1])
        self.assertFalse(f.dest.exists())

    def test_final_recheck_cleans_staged_output(self):
        f = self.f
        f.plan()
        old = spring.legacy.export

        def drift(*args):
            grid = old(*args)
            (f.out / "manifest.sha256").write_text("drift")
            return grid

        with (
            patch.object(spring.legacy, "export", drift),
            self.assertRaisesRegex(ValueError, "Changed review"),
        ):
            tool.export(*self.paths, [1, 2])
        self.assertFalse(f.dest.exists())
        self.assertFalse(list(f.root.glob(".checked-*")))


if __name__ == "__main__":
    unittest.main()
