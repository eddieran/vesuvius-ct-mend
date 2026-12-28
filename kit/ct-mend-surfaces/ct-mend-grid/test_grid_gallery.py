"""Synthetic checks for native sections and immutable proposal geometry."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

import grid_gallery as gg


class GalleryTests(unittest.TestCase):
    def setUp(self):
        qa = Path(__file__).resolve().parent / "outputs/qa/grid-gallery"
        qa.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=qa)
        self.addCleanup(tmp.cleanup)
        self.p = Path(tmp.name)
        (self.p / "0").mkdir()
        self.data = np.arange(512, dtype="u1").reshape(8, 8, 8)
        self.file = self.p / "0/0.0.0"
        self.data.tofile(self.file)
        self.scan = gg.Sections(
            self.p,
            np.array([8, 8, 16]),
            np.array([8] * 3),
            ".",
            {"tile_sha256": {"0.0.0": gg.gm.mend.checksum(self.file)}, "missing": []},
        )

    def test_zyx_transposes(self):
        for axes, expected in zip(
            gg.PLANES,
            (self.data[5, 2:7, 1:6], self.data[3:8, 4, 1:6], self.data[3:8, 2:7, 3]),
        ):
            got = self.scan.plane([3, 4, 5], 2, axes)
            np.testing.assert_array_equal(got, expected)

    def test_missing_pixels_and_real_zero(self):
        got = self.scan.plane([7, 3, 2], 2, gg.PLANES[0])
        self.assertTrue(np.isnan(got[:, 3:]).all())
        self.assertTrue(np.isfinite(got[:, :3]).all())
        raw = self.scan.plane([0, 0, 0], 1, gg.PLANES[0])
        self.assertTrue(np.isnan(raw[0]).all())
        self.assertEqual(raw[1, 1], 0)
        photo = gg.photo(raw, 0, 255)
        self.assertEqual(photo.getpixel((400, 400)), (0, 0, 0))
        self.assertNotEqual(photo.getpixel((0, 0)), (0, 0, 0))

    def test_changed_data(self):
        self.file.write_bytes(bytes(512))
        with self.assertRaisesRegex(ValueError, "Changed"):
            self.scan.plane([3, 3, 3], 2, gg.PLANES[0])

    def test_intersections_and_missing_faces(self):
        y, x = np.mgrid[0:2, 0:2]
        g = np.stack((x, y, 4 * x), axis=-1).astype(float)
        m = x + y == 2
        hits = list(gg.segments(g, m, gg.PLANES[0], 1))
        self.assertEqual([h[0] for h in hits], [False, True])
        for _, p, q in hits:
            self.assertEqual(p[0], 0.25)
            self.assertEqual(q[0], 0.25)
        g[m] = -1
        self.assertEqual(len(list(gg.segments(g, m, gg.PLANES[0], 1))), 1)

    def test_proposal_identity_and_no_mutation(self):
        y, x = np.mgrid[1:9, 1:9]
        g = np.stack((x, y, x + y), axis=-1).astype("f")
        g[3:5, 3:5] = -1
        p = np.full((4, 3), 4, dtype="<f4")
        row = {
            "id": 7,
            "at": [4, 4],
            "nodes": 4,
            "accepted": False,
            "missing": [],
            "proposal_sha256": gg.gm.digest(p.tobytes()),
            "risk": {"reject": ["reason"]},
        }
        size = np.array([20] * 3)
        np.save(self.p / "proposal-007.npy", p)
        grid, m, center, _loc, at = gg.patch(g, self.p, row, size)
        np.testing.assert_array_equal(grid[m], p)
        np.testing.assert_array_equal(center, [4, 4, 4])
        self.assertTrue((g[3:5, 3:5] == -1).all())
        np.save(self.p / "proposal-007.npy", p + 1)
        with self.assertRaises(ValueError):
            gg.patch(g, self.p, row, size)
        row.update(id=8, unsupported="missing sampled CT")
        grid, m, _, _, at = gg.patch(g, self.p, row, size)
        self.assertFalse(m[at])
        self.assertTrue((grid[m] == -1).all())


if __name__ == "__main__":
    unittest.main()
