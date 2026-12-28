"""Analytic controls for the natural defect section viewer. No network or CT required."""

import json
import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import prize_natural as n


def source_grids(planes):
    needed = {key.split('-')[0] for key in planes}
    n.require(bool(needed) and needed <= {x['name'] for x in n.CHARTS}, 'Unknown chart')
    return {x['name']: n.gm.read_grid(n.CACHE/x['mesh'])[0] for x in n.CHARTS
            if x['name'] in needed}


class SectionTests(unittest.TestCase):
    def test_single_scroll_requires_only_one_grid(self):
        from unittest.mock import patch
        with patch.object(n.gm, 'read_grid', return_value=('grid', {})) as read:
            self.assertEqual(source_grids({'814-25': []}), {'814': 'grid'})
            read.assert_called_once_with(n.CACHE/n.CHARTS[0]['mesh'])
            with self.assertRaises(ValueError):
                source_grids({'unknown-99': []})


    def test_parallel_lines(self):
        a = np.array([[[0., 0.], [10., 0.]]])
        b = a + [0, 14]
        d, center = n.separation(a, b)
        self.assertEqual(d, 14)
        self.assertEqual(center[1], 7)
        self.assertEqual(n.separation(b, a)[0], d)
        self.assertEqual(n.separation(a, a)[0], 0)
        self.assertIsNone(n.separation(a[:0], a)[0])

    def test_midpoints(self):
        a = np.array([[[0., 0.], [10., 0.]]])
        b = np.array([[[0., 0.], [2., 0.]], [[8., 0.], [10., 0.]]])
        self.assertEqual(n.separation(a, b)[0], 3)
        self.assertEqual(n.separation(b, a)[0], 3)

    def test_stepped_sheet(self):
        y, x = np.mgrid[:3, :3]
        sheet = np.stack((x, y, 4*y+2), axis=-1)
        mask = np.zeros((3, 3), bool)
        mask[1, 1] = True
        lines = n.sections(sheet, mask)
        self.assertEqual(list(lines), list(range(2, 11)))
        for z, xy in lines.items():
            np.testing.assert_allclose(xy[..., 1], (z-2)/4)
            self.assertTrue(np.all(np.linalg.norm(xy[:, 1]-xy[:, 0], axis=1) > 0))

    def test_coplanar_and_single_vertex(self):
        mask = np.array([[True, False], [False, False]])
        grid = np.array([[[0., 0., 1.], [1., 0., 1.]], [[0., 1., 1.], [1., 1., 1.]]])
        self.assertEqual(len(n.sections(grid, mask)[1]), 3)
        grid[0, 0, 2] = 0.
        lines = n.sections(grid, mask)
        self.assertEqual(list(lines), [1])
        self.assertEqual(len(lines[1]), 1)

    def test_texture_separation(self):
        y, x = np.mgrid[:120, :120]
        interior = x >= 60
        pairs = n.seam_pairs(interior)
        self.assertEqual(len(pairs), 104)
        for (a, b), (c, d) in pairs:
            self.assertTrue(interior[a-8:a+9, b-8:b+9].all())
            self.assertFalse(interior[c-8:c+9, d-8:d+9].any())
        self.assertEqual(n.agreement(x, pairs), 1)
        self.assertEqual(n.agreement(np.where(interior, x, y), pairs), -1)
        self.assertIsNone(n.agreement(0*x, pairs))
        with self.assertRaises(ValueError):
            n.texture_values(np.full((4, 4), np.nan))

    def test_inputs(self):
        doc = HERE/'docs/prize' if (HERE/'docs/prize'/n.LOCK).exists() else HERE
        small, full = doc/'natural-demo.sha256', doc/n.LOCK
        self.assertEqual(n.sha(small), n.DEMO_SHA)
        self.assertEqual(n.sha(full), n.LOCK_SHA)
        self.assertLess(set(small.read_text().splitlines()), set(full.read_text().splitlines()))

    def test_report(self):
        doc = HERE/'docs/prize' if (HERE/'docs/prize'/n.LOCK).exists() else HERE
        report = json.loads((doc/'natural-report.json').read_text())
        self.assertEqual(report['totals'], n.describe(report['rows']))
        self.assertEqual(report['totals']['located'], 42)
        self.assertEqual(report['totals']['both_clear']['flagged'], 1)
        self.assertEqual(report['totals']['all_numeric']['common'], 6005)
        self.assertEqual(report['totals']['all_numeric']['charts'], 26)


def verify_atlas(out):
    """Read native CT bytes directly, bypassing the section loader and display code."""
    names = [p.relative_to(out).as_posix() for p in out.rglob('*')
             if p.is_file() and p != out/'manifest.sha256']
    n.require(n.digest_list(out, names) == (out/'manifest.sha256').read_text(), 'Changed atlas')
    raw = (out/'index.html').read_text().split('const {rows,display,tile}=', 1)[1]
    page, _ = json.JSONDecoder().raw_decode(raw)
    report = json.loads((out/'report.json').read_text())
    planes = json.loads((out/'planes.json').read_text())
    n.require(page['rows'] == report['rows'] and n.describe(page['rows']) == report['totals'],
              'Report changed')
    grids = source_grids(planes)
    roots = {x['name']: n.CACHE/x['volume']/'0' for x in n.CHARTS}
    reads = valid = checks = 0
    for row in page['rows']:
        key = row['key']
        if key not in planes:
            n.require('planes' not in row, 'Missing frames')
            continue
        name = key.split('-')[0]
        src, root = grids[name], roots[name]
        sl, mask = n.gm.mend.select(src, row['at'])
        bundle = page['display'][key]
        n.require(planes[key] == bundle['frames'], 'Changed numerical record')
        crops = np.asarray(Image.open(out/(key+'.png')))
        for i, (x, y, z, distance, complete) in enumerate(planes[key]):
            iy, ix = divmod(i, 16)
            crop = crops[iy*67:(iy+1)*67, ix*67:(ix+1)*67]
            if not complete:
                n.require(not crop.any(), 'Incomplete frame presented as data')
                continue
            valid += 1
            for dx, dy in ((-33,-33), (-33,33), (0,0), (33,-33), (33,33)):
                c, b, a = z, y+dy, x+dx
                path = root/str(c//128)/str(b//128)/str(a//128)
                with path.open('rb') as tile:
                    tile.seek(((c%128)*128+b%128)*128+a%128)
                    actual = tile.read(1)
                n.require(actual == bytes([crop[33+dy, 33+dx]]), 'CT byte mismatch')
                reads += 1
        # Rebuild the peak section with an independent triangle iterator.
        peak = max((f for f in planes[key] if f[3] is not None), key=lambda f: f[3])
        traces = []
        for raw_grid in bundle['grids']:
            grid = np.array(raw_grid).reshape(src[sl].shape)
            n.require(np.array_equal(grid[~mask], src[sl][~mask]), 'Changed original vertex')
            hits = n.gg.segments(grid, mask, (0, 1, 2), peak[2])
            traces.append(np.array([[a, b] for changed, a, b in hits if changed
                                    and np.linalg.norm(a-b) > 1e-9]))
        d = n.separation(*traces)[0]
        n.require(abs(peak[3] - d) <= 0.0000051, 'Different peak XY separation')
        checks += 1
    print('CT bytes', reads, 'complete sections', valid, 'independent peak traces', checks)


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--atlas':
        verify_atlas(Path(sys.argv[2]))
    else:
        unittest.main()
