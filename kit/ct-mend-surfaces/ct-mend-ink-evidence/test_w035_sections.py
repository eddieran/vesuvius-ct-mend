"""Synthetic checks for the w035 cross sections, independent of cached volumes."""

import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from w035_sections import build, intersect, section


class CrossSections(unittest.TestCase):
    def test_curved_bilinear(self):
        v, u = np.mgrid[0:2, 0:2]
        grid = np.stack((u, v, 3 * v + u + 2 * u * v), axis=-1)
        x, y, z = intersect(grid, 2).T
        np.testing.assert_allclose(z, 2)
        np.testing.assert_allclose(y, (2 - x) / (3 + 2 * x))
        self.assertTrue(np.all(np.diff(x) > 0))

    def test_knot_and_degenerate(self):
        v, u = np.mgrid[0:3, 0:2]
        grid = np.stack((u, v, 10 * v + 3 * u), axis=-1)
        p = intersect(grid, 11)
        self.assertLess(np.linalg.norm(p - [1 / 3, 1, 11], axis=1).min(), 1e-12)
        with self.assertRaises(ValueError):
            intersect(grid, 21)
        with self.assertRaises(ValueError):
            intersect(grid[::-1], 11)

    def test_native_zyx_across_chunks(self):
        data = np.zeros((128, 128, 128), dtype=np.uint8)
        data[1] = np.arange(128)[:, None] + np.arange(128)[None, :] * 2

        def block(name, **kwargs):
            self.assertEqual(kwargs["mode"], "r")
            return data + blocks[name]

        blocks = {f"ct/0/1/{y}/{x}": 7 * y + 5 * x for y in (0, 1) for x in (0, 1)}
        with patch("numpy.memmap", side_effect=block):
            pixels = section(str, "ct", 129, 127, 129, half=3)
            y, x = np.mgrid[124:131, 126:133]
            expect = y % 128 + (x % 128) * 2 + (y // 128) * 7 + (x // 128) * 5
            np.testing.assert_array_equal(pixels, expect % 256)
            with self.assertRaises(KeyError):
                section(str, "ct", 129, 127, 257, half=3)

    def test_existing_output_protected(self):
        with self.assertRaises(FileExistsError):
            build(Path(__file__).parent)


if __name__ == "__main__":
    unittest.main()
