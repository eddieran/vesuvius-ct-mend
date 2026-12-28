"""Offline, synthetic checks for chunk-exact CT Mend sampling."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy import ndimage

import sparse_ct
from tile_support import TileSupport


def sample(src, points):
    return sparse_ct.checked(src, np.asarray(points), order=1, output=np.float32)


class TileTests(unittest.TestCase):
    def setUp(self):
        qa = Path(__file__).resolve().parent / "outputs/qa/tile-support"
        qa.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=qa)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.level = self.root / "0"
        self.level.mkdir()
        self.header = {"axes": [{"name": a} for a in "zyx"], "datasets": [{"path": "0"}]}
        self.doc = dict(zarr_format=2, compressor=None, filters=None, dtype="|u1",
                        order="C", chunks=[8]*3, shape=[24]*3, dimension_separator="/")
        self.metadata()

    def metadata(self):
        (self.root/".zattrs").write_text(json.dumps({"multiscales": [self.header]}))
        (self.level/".zarray").write_text(json.dumps(self.doc))

    def volume(self, shape=(24,)*3, step=(8,)*3, sep="/"):
        self.doc.update(shape=shape, chunks=step, dimension_separator=sep)
        self.metadata()
        ct = np.random.default_rng(24).integers(0, 256, size=shape, dtype=np.uint8)
        for k in np.ndindex(*np.ceil(np.divide(shape, step)).astype(int)):
            pos = np.multiply(k, step)
            src = ct[tuple(map(slice, pos, pos+step))]
            dest = self.level / sep.join(map(str, k))
            dest.parent.mkdir(parents=True, exist_ok=True)
            padded = np.zeros(step, dtype="u1")
            padded[tuple(map(slice, src.shape))] = src
            padded.tofile(dest)
        return ct

    def test_seams_partial_edges_and_local_precision(self):
        ct = self.volume((29, 36, 31), (8, 9, 10), ".")
        lo, hi = np.array([3, 5, 6]), np.array([29, 28, 31])
        src = TileSupport(self.root, lo, hi)
        dense = ct[tuple(map(slice, lo, hi))]
        self.assertEqual(src.shape, dense.shape)
        with self.assertRaises(TypeError):
            np.asarray(src)
        for dtype in ("f", "d"):
            pts = np.random.default_rng(30).random((3, 70, 31))*(hi-lo-1)[:, None, None]
            pts[:, 0, :4] = np.stack([[0, 0, 0], [4, 3, 3], [4.5, 3.9, 3], hi-lo-1], axis=1)
            pts = pts.astype(dtype)
            got = sample(src, pts)
            self.assertEqual(got.dtype, np.float32)
            self.assertEqual(got.tobytes(), sample(dense, pts).tobytes())
        self.assertEqual(src.count, 4340)
        self.assertFalse(src.missing)
        self.assertIn("3.3.3", src.needed)

    def test_disjoint_crossings_no_spurious_corner(self):
        ct = self.volume()
        src = TileSupport(self.root, [0]*3, ct.shape)
        (self.level/"0/1/1").write_bytes(b"bad but unused")
        p = np.array([[3.1, 4.3], [7.2, 5.1], [3.5, 7.9]])
        with patch("tile_support.np.memmap", wraps=np.memmap) as reads:
            np.testing.assert_array_equal(sample(src, p), sample(ct, p))
        keys = {"0/0/0", "0/1/0", "0/0/1"}
        self.assertEqual(src.needed, keys)
        self.assertEqual({c.args[0].relative_to(self.level).as_posix() for c in reads.call_args_list}, keys)
        self.assertEqual(reads.call_count, 3)

    def test_128_chunks_eight_corners_and_sparse_large_extent(self):
        self.volume((130,)*3, (128,)*3)
        # This logical box would need a terabyte densely. Only the eight
        # corners of a tiny patch are backed by real chunks.
        self.doc["shape"] = (10000,)*3
        self.metadata()
        src = TileSupport(self.root, [120]*3, [9999]*3)
        dense, missing = sparse_ct.read(self.root, [120]*3, [130]*3)
        self.assertFalse(missing)
        p = np.array([[7.25, 7, 7.55], [7.125, 7.9, 6.5], [7.1, 6, 7.99]])
        self.assertEqual(sample(src, p).tobytes(), sample(dense, p).tobytes())
        self.assertEqual(len(src.needed), 8)
        self.assertEqual(src.count, 3)
        with self.assertRaises(sparse_ct.MissingSamples):
            sample(src, [[300], [500], [700]])
        self.assertEqual(src.missing, {"3/4/6"})
        self.assertEqual(src.count, 3)

    def test_all_missing_recorded_before_read_and_accumulated(self):
        src = TileSupport(self.root, [0]*3, [24]*3)
        with patch("tile_support.np.memmap") as reads:
            with self.assertRaises(sparse_ct.MissingSamples):
                sample(src, np.full((3, 1), 7.125))
            self.assertEqual(src.missing, {"/".join(map(str, k)) for k in np.ndindex(2, 2, 2)})
            reads.assert_not_called()
        with self.assertRaises(sparse_ct.MissingSamples):
            sample(src, [[18], [20], [21]])
        self.assertEqual(src.needed, src.missing)
        self.assertEqual(len(src.needed), 9)
        self.assertEqual(src.count, 0)

    def test_zero_weight_corner_and_last_index_match_sparse(self):
        ct = self.volume()
        (self.level/"0/0/1").unlink()
        for end, x in [(12, 7), (9, 8)]:
            lo, hi = [0]*3, [8, 8, end]
            sparse = sparse_ct.Support(sparse_ct.read(self.root, lo, hi)[0])
            for src in (sparse, TileSupport(self.root, lo, hi)):
                with self.assertRaises(sparse_ct.MissingSamples):
                    sample(src, [[2], [3], [x]])
        src = TileSupport(self.root, [0, 0, 7], [8, 8, 8])
        self.assertEqual(sample(src, [[1], [1], [0]])[0], ct[1, 1, 7])
        self.assertEqual(src.needed, {"0/0/0"})

    def test_bad_chunk_and_bounds(self):
        src = TileSupport(self.root, [0]*3, [24]*3)
        for p, error in [(np.nan, ValueError), (-.01, sparse_ct.MissingSamples),
                         (23.1, sparse_ct.MissingSamples)]:
            with self.assertRaises(error):
                sample(src, [[0], [0], [p]])
        (self.level/"0/0").mkdir(parents=True)
        (self.level/"0/0/0").write_bytes(bytes(511))
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            sample(src, [[0], [0], [0]])
        self.assertEqual(src.count, 0)
        for lo, hi in [([-1]*3, [3]*3), ([0]*3, [25]*3), ([0.0]*3, [20]*3), ([1]*3, [1]*3)]:
            with self.assertRaises(ValueError):
                TileSupport(self.root, lo, hi)

    def test_header(self):
        for target, field, value in [
            (self.header, "axes", list("xyz")), (self.header, "datasets", [{"path": "1"}]),
            (self.doc, "chunks", [8, 4, 8]), (self.doc, "order", "F"),
            (self.doc, "compressor", {}), (self.doc, "filters", ["bad"]),
            (self.doc, "dtype", "|u2"), (self.doc, "dimension_separator", "../"),
            (self.doc, "shape", [24.0]*3), (self.doc, "zarr_format", 3),
        ]:
            with self.subTest(field=field), patch.dict(target, {field: value}):
                self.metadata()
                with self.assertRaises(ValueError):
                    TileSupport(self.root, [0]*3, [8]*3)

    def test_ct_mend_bitwise_two_stages(self):
        import ct_mend
        import sheet_repair

        ct = self.volume((64, 192, 192), (32,)*3)
        lo, hi = np.array([3, 9, 10]), np.array([61, 186, 187])
        y, x = np.mgrid[0:7, 0:7]*20+32
        cut = np.stack((x, y, 31.25+np.sin(x/30)), axis=-1).astype("f")
        cut[2:-2, 2:-2] = -1
        dense = ct[tuple(map(slice, lo, hi))]
        ref, info, aux = ct_mend.solve(cut, dense, lo)
        src = TileSupport(self.root, lo, hi)
        with patch.object(sheet_repair, "ndimage", sparse_ct.LocalSampling()):
            pred, details, extra = ct_mend.solve(cut, src, lo)
        self.assertEqual(src.count, 4*40*40*25)
        self.assertLess(len(src.needed), 2*6*6)
        self.assertEqual(ref.tobytes(), pred.tobytes())
        self.assertEqual(info, details)
        for k in ("seed", "v1"):
            self.assertEqual(aux[k].tobytes(), extra[k].tobytes())


if __name__ == "__main__":
    unittest.main()
