import unittest

import numpy as np

from ink_center_audit import compare
from ink_centered import axis, phase, render
from ink_t2_sites import STEP


class CenterTests(unittest.TestCase):
    def test_integer(self):
        for nodes in (291, 262):
            self.assertEqual(phase(nodes, nodes * 20, 0.05), 0.5)

    def test_fractional(self):
        self.assertEqual(phase(255, 5227, STEP), 0.736328125)
        self.assertEqual(phase(283, 5801, STEP), 0.73486328125)

    def test_distinct_axes(self):
        x = axis(2432, 255, 5227, STEP)
        y = axis(2432, 283, 5801, STEP)
        self.assertTrue(np.all(x > y))
        self.assertEqual(x.shape, (128,))
        self.assertEqual(x.dtype, np.float32)
        np.testing.assert_allclose(
            x, (np.arange(2432, 2560) + 0.736328125) * STEP, atol=2e-5
        )

    def test_fail_closed(self):
        for args in ((0, 10, 0.05), (1, 0, 0.05), (1, 5, np.nan), (1, 5, 0)):
            with self.assertRaises(ValueError):
                phase(*args)
        for start in (-128, 1, 5120):
            with self.assertRaises(ValueError):
                axis(start, 255, 5227, STEP)
        with self.assertRaises(ValueError):
            render(np.zeros((291, 262, 3), np.float32))
        with self.assertRaises(ValueError):
            render(np.full((283, 255, 3), -1, np.float32))

    def test_partition_corners(self):
        shape = (28, 1024, 1024)
        ref = np.zeros(shape, np.uint8)
        before, after = np.zeros_like(ref), np.zeros_like(ref)
        before[0, 255, 255] = 255
        before[0, 256, 255] = 1
        after[-1, -1, -1] = 1
        c = compare(before, after, ref)
        self.assertEqual(
            c["calibration"],
            {"tiles": 4, "voxels": 1835008, "before": 1, "after": 0, "exact_after": 4},
        )
        self.assertEqual(
            c["remaining"],
            {
                "tiles": 60,
                "voxels": 27525120,
                "before": 1,
                "after": 1,
                "exact_after": 59,
            },
        )
        with self.assertRaises(ValueError):
            compare(before[0], after, ref)


class TransferTests(unittest.TestCase):
    def test_new_phase(self):
        self.assertEqual(phase(297, 6088, STEP), 0.734130859375)
        self.assertEqual(phase(395, 8097, STEP), 0.728759765625)

    def test_derive_local_stack(self):
        from unittest.mock import patch

        from replay_w043 import render_tile

        y, x = np.indices((26, 26), dtype="f")
        mesh = np.stack([20 * x, 20 * y, np.full_like(x, 100)], axis=-1)

        def read(_, lo, hi):
            return np.full(hi - lo, 73, dtype=np.uint8)

        with patch("replay_w043.mend.read_ct", side_effect=read):
            result = render_tile(mesh, [520, 520], [0.05] * 2, [128, 128], None)
            self.assertEqual(result.shape, (28, 128, 128))
            self.assertTrue(np.all(result == 73))

    def test_invalid_tile_support(self):
        from replay_w043 import render_tile

        for pos in ([0, 128], [128, 128], [128], [-128, 128]):
            with self.assertRaises(ValueError):
                render_tile(
                    np.full((26, 26, 3), -1, np.float32),
                    [520, 520],
                    [0.05] * 2,
                    pos,
                    None,
                )
