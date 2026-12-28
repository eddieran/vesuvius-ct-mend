"""Compare natural mesh repairs at their seam and across every intersecting XY plane."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, maximum_filter, minimum_filter

HERE = Path(__file__).resolve().parent
KIT = next(p for p in (HERE / 'kit/ct-mend-surfaces', HERE.parent / 'kit/ct-mend-surfaces',
                        HERE) if (p / 'spring_review.py').is_file())
sys.path.insert(0, str(KIT))
import spring_review
import gapfill_reference as gf
import grid_gallery as gg
from fiber_links import boundaries, triangles
from fiber_surface import areas, label_pixels, surface
from sources import BUCKET, CACHE, digest_list, prepare, sha
from sparse_ct import MissingSamples

gm = gg.gm
CHARTS = [
    dict(name='814', micron=9.362, count=34,
         mesh='PHerc0814/segments/20250926165636-auto_trace_20250926165636789/mesh/'
              '20250926165636-on-20250804134230-9.362um.tifxyz',
         volume='PHerc0814/volumes/20250804134230-9.362um-1.2m-113keV-masked.zarr'),
    dict(name='1447', micron=8.640, count=8,
         mesh='PHerc1447/segments/20250703034159-auto_grown_20250703034159599/'
              'mesh/intermediate/tifxyz_original',
         volume='PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr'),
]
RADIUS = 33
TILE = RADIUS * 2 + 1
LOCK = 'natural-inputs.sha256'
LOCK_SHA = 'c0c767b718e7fc835c25861ebb56747d1945dbe7847fba3a2234f056be2019ba'
DEMO_SHA = "df0019848e7e71263de5e540fabfb1ab68319ec5d32b76bcdf28aa6fba43e001"
NOTICE = ('Prior examples, natural defects without a reference. Distance marks disagreement. '
          'Both surfaces can be wrong. Neither a clearance to export nor evidence of ink.')


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def texture_values(image):
    """Doubled angle anisotropy. The full filter support has radius 3 + 5 pixels."""
    f = np.asarray(image, float)
    require(np.isfinite(f).all(), 'Missing CT')
    x = gaussian_filter(f, 1, order=(0, 1), radius=3)
    y = gaussian_filter(f, 1, order=(1, 0), radius=3)
    return np.stack([gaussian_filter(a, 2, radius=5) for a in (x*x-y*y, 2*x*y)], -1)


def seam_pairs(touched):
    """For each horizontal or vertical seam edge, compare two disjoint 17x17 supports."""
    inside = minimum_filter(touched, size=17, mode='constant', cval=0)
    outside = ~maximum_filter(touched, size=17, mode='constant', cval=1)
    pairs = []
    for axis in (0, 1):
        start = np.argwhere(np.diff(touched, axis=axis))
        step = np.eye(2, dtype=int)[axis]
        left, right = start - 8*step, start + 9*step
        keep = (left[:, axis] >= 0) & (right[:, axis] < touched.shape[axis])
        a, b = left[keep], right[keep]
        ok = inside[tuple(a.T)] & outside[tuple(b.T)]
        rev = inside[tuple(b.T)] & outside[tuple(a.T)]
        for s, t, use in ((a, b, ok), (b, a, rev)):
            pairs.append(np.stack((s[use], t[use]), axis=1))
    return np.concatenate(pairs)


def agreement(image, pairs):
    field = texture_values(image)
    inner, outer = (field[tuple(x.T)] for x in pairs.transpose(1, 0, 2))
    den = (inner**2 + outer**2).sum()
    return round(float(2*(inner*outer).sum()/den), 7) if den else None


def sections(grid, mask):
    """Map integer Z to nonzero XY line segments of touched triangles only."""
    ix, tag, _ = triangles(mask)
    xyz = grid.reshape(-1, 3)[ix[tag != 0]].astype(float)
    low = np.ceil(xyz[..., 2].min(axis=1)).astype(int)
    high = np.floor(xyz[..., 2].max(axis=1)).astype(int)
    out = {}
    for z in range(low.min(), high.max()+1):
        t = xyz[(low <= z) & (high >= z)]
        if not len(t):
            continue
        a, b = t, np.roll(t, -1, axis=1)
        u, v = a[..., 2] - z, b[..., 2] - z
        hit = (u == 0) | (u*v < 0)
        frac = np.divide(u, u-v, out=np.zeros_like(u), where=(u != v))
        xy = a[..., :2] + frac[..., None]*(b[..., :2] - a[..., :2])
        # An exact single vertex gives no line. A coplanar triangle has three edges.
        count = hit.sum(axis=1)
        pair = count == 2
        lines = xy[pair][hit[pair]].reshape(-1, 2, 2)
        if (count == 3).any():
            plane = xy[count == 3]
            edges = np.stack((plane, np.roll(plane, -1, axis=1)), -2)
            lines = np.concatenate((lines, edges.reshape(-1, 2, 2)))
        lines = lines[np.linalg.norm(lines[:, 1]-lines[:, 0], axis=1) > 1e-9]
        if len(lines):
            out[z] = lines
    return out


def directed(a, b):
    sample = np.concatenate([a.reshape(-1, 2), a.mean(axis=1)])
    p, d = b[:, 0], b[:, 1] - b[:, 0]
    t = ((sample[:, None] - p)*d).sum(-1) / (d*d).sum(-1)
    foot = p + t.clip(0, 1)[..., None]*d
    dist = np.linalg.norm(foot - sample[:, None], axis=-1)
    i = np.argmax(dist.min(axis=1))
    j = np.argmin(dist[i])
    return float(dist[i, j]), (sample[i] + foot[i, j])/2


def separation(a, b):
    if not len(a) or not len(b):
        return None, (a if len(a) else b).mean(axis=(0, 1))
    return max(directed(a, b), directed(b, a), key=lambda x: x[0])


def frames(grids, mask, view, stem):
    parts = [sections(g, mask) for g in grids]
    heights = sorted(set.union(*(set(d) for d in parts)))
    require(heights, 'Empty patch')
    empty = np.empty((0, 2, 2))
    images = np.zeros(((len(heights)+15)//16, 16, TILE, TILE), dtype='u1')
    records = []
    for j, z in enumerate(heights):
        a, b = [d.get(z, empty) for d in parts]
        distance, xy = separation(a, b)
        center = [*np.rint(xy).astype(int).tolist(), int(z)]
        plane = view.plane(center, RADIUS, gg.PLANES[0])
        valid = np.isfinite(plane).all()
        if valid:
            images[j//16, j%16] = plane
        d = None if distance is None else round(distance, 5)
        records.append([*center, d, bool(valid)])
    atlas = images.transpose(0, 2, 1, 3).reshape(-1, TILE*16)
    Image.fromarray(atlas).save(stem.with_suffix('.png'))
    indices, labels, uv = triangles(mask)
    return dict(frames=records, faces=indices[labels > 0].tolist(), uv=uv.tolist(),
                grids=[g.reshape(-1, 3).tolist() for g in grids],
                boundary=boundaries(mask.astype('u1'))['1'])


def panel(grids, mask, tile, stem):
    touched = label_pixels(mask)[0].astype(bool)
    pairs = seam_pairs(touched)
    # A missing source block invalidates the entire paired chart.
    samples = []
    for g in grids:
        coords = surface(g)[0][..., ::-1].transpose(2, 0, 1)
        try:
            samples.append(tile.sample(coords, order=1, output=np.float32))
        except MissingSamples:
            return None
    a, b = samples
    require(np.array_equal(a[~touched], b[~touched]), 'Changed intact chart')
    window = np.percentile(samples, [1, 99])
    require(window[1] > window[0], 'Empty CT display range')
    joined = np.concatenate(samples, axis=1)
    raw = np.clip((joined-window[0])*255/np.ptp(window), 0, 255)
    Image.fromarray(np.rint(raw).astype('u1')).save(stem.parent / (stem.name+'-uv.png'))
    return dict(pairs=len(pairs), D=[agreement(im, pairs) for im in samples],
                window=window.round(6).tolist(), shape=list(a.shape))


def peer(grid, sl, hole, pos, geometry, ct):
    try:
        region, m = geometry.window(grid, *pos)
        if any(a.start != b.start-2 or a.stop != b.stop+2 for a, b in zip(region, sl)) \
                or not np.array_equal(m, np.pad(hole, 2)):
            return None, 'different component'
        answer = geometry.propose(grid[region].copy(), m, ct)
    except FileNotFoundError:
        return None, 'missing CT'
    except geometry.Uncertain as exc:
        return None, str(exc)
    g = answer.grid[2:-2, 2:-2]
    require(np.array_equal(g[~hole], grid[sl][~hole]) and np.isfinite(g).all()
            and not gm.mend.invalid(g).any(), 'Changed fixed points or invalid grid')
    try:
        answer.check()
    except geometry.Uncertain as exc:
        return g, str(exc)
    return g, 'pass'


def scan(spec, out, geometry, volume, allowed, used, demo):
    name = spec['name']
    mesh, vol = CACHE / spec['mesh'], CACHE / spec['volume']
    src, _, stamp, size, step, sep = gm.inspect(mesh, vol)
    used.update(spec['mesh']+'/'+k for k in stamp['source'])
    used.update(spec['volume']+'/'+k for k in stamp['headers'])
    pfx = spec['volume']+'/0/'
    plan = out / ('review-'+name)
    positions = gm.locate(src)
    require(len(positions) == spec['count'], 'Unexpected mesh')
    selected = [25] if demo else range(1, spec['count']+1)
    rows = gm.plan(mesh, vol, plan, [positions[i-1] for i in selected])
    spring = spring_review.review(mesh, plan)['rows']
    require(not rows['missing'] and len(spring) == len(selected), 'Unexpected source')
    used.update(pfx+k for k in rows['tile_sha256'])

    def fetch(key):
        if allowed is not None and pfx+key not in allowed:
            raise FileNotFoundError(key)
        payload = (vol/'0'/key).read_bytes()
        used.add(pfx+key)
        return payload

    class Missing:
        def __contains__(self, key):
            return allowed is not None and pfx+key not in allowed

    class Tiles(gm.TileSupport):
        def _check(self, groups):
            if any(k in Missing() for *_, keys in groups for k in keys):
                raise MissingSamples('Outside frozen cache')
            super()._check(groups)

    ct = volume.Zarr(vol/'0', fetch)
    view = gg.Sections(vol, size, step, sep, {'tile_sha256': {}, 'missing': []})
    view.absent = Missing()
    tile = Tiles(vol, np.zeros(3, int), size)
    covered = np.zeros(src.shape[:2], bool)
    ids, _, _ = triangles(covered)
    touched = np.zeros(len(ids), bool)
    for r in spring:
        i = 25 if demo else r['id']
        stem = out / f"{name}-{i:02}"
        sl, mask = gm.mend.select(src, r['at'])
        rec = dict(key=stem.name, micron=spec['micron'], at=r['at'], nodes=r['nodes'],
                   mend=r['status'], elastic=r['elastic']['peak'] if r['elastic'] else None)
        print(stem.name, r['status'], end=' ', flush=True)
        alternative, rec['gapfill'] = peer(src, sl, mask, r['at'], geometry, ct)
        print(rec['gapfill'], flush=True)
        file = plan / f"proposal-{r['id']:03}.npy"
        extra = None
        if file.exists() and alternative is not None:
            proposal = src[sl].copy()
            proposal[mask] = np.load(file, allow_pickle=False)
            grids = [proposal, alternative]
            # Deduplicate by source triangle index, never by overlapping crop area.
            covered[sl] = mask
            local = covered.ravel()[ids].any(1)
            require(not touched[local].any(), 'Overlapping repairs')
            touched |= local
            covered[sl] = False
            rec['area_mm2'] = [round(areas(g, mask, spec['micron'])['changed_mm2'], 7)
                               for g in grids]
            rec['vertex_peak'] = round(float(np.linalg.norm(
                proposal[mask] - alternative[mask], axis=1).max()), 5)
            extra = frames(grids, mask, view, stem)
            layers = extra['frames']
            rec['panel'] = panel(grids, mask, tile, stem)
            d = [a[3] for a in layers if a[3] is not None]
            rec.update(planes=len(layers), common=len(d), max_xy=max(d) if d else None,
                       high=sum(x > 10 for x in d), complete=sum(a[4] for a in layers))
        yield rec, extra
    used.update(pfx+k for k in tile.needed - tile.missing)
    used.update(pfx+k for k, v in view.seen.items() if v)
    require(gm.identity(mesh, vol) == stamp, 'Input changed during run')


def describe(rows):
    paired = [r for r in rows if 'planes' in r]
    clear = [r for r in paired if r['mend'] == 'no_alert' and r['gapfill'] == 'pass']

    def group(data):
        images = [r for r in data if r['panel'] and None not in r['panel']['D']]
        return dict(
            pairs=len(data), nodes=sum(r['nodes'] for r in data),
            area_mm2=[round(sum(r['area_mm2'][j] for r in data), 5) for j in (0, 1)],
            **{k: sum(r[k] for r in data) for k in ('planes', 'common', 'complete', 'high')},
            flagged=sum(r['high'] > 0 for r in data), charts=len(images),
            seam_D=[round(float(np.mean([r['panel']['D'][j] for r in images])), 6)
                    for j in (0, 1)] if images else None,
            higher_mend_D=sum(r['panel']['D'][0] > r['panel']['D'][1] for r in images),
        )
    return dict(located=len(rows),
                mend={k: sum(r['mend'] == k for r in rows)
                      for k in sorted({r['mend'] for r in rows})},
                gapfill_pass=sum(r['gapfill'] == 'pass' for r in rows),
                all_numeric=group(paired), both_clear=group(clear))


def run(out, online=False, inventory=False, demo=False):
    gm.outside(out, CACHE, gf.REF)
    filename = 'natural-demo.sha256' if demo else LOCK
    lock = HERE/'docs/prize'/filename
    if not lock.is_file():
        lock = HERE/filename
    allowed = None
    if inventory:
        require(not online, 'Local cache only')
    else:
        require(sha(lock) == (DEMO_SHA if demo else LOCK_SHA), 'Changed source list')
        pins = {k: h for h, k in (s.split('  ', 1) for s in lock.read_text().splitlines())}
        keys = list(pins)
        allowed = set(keys)
        for k in keys:
            p = CACHE/k
            require(p.resolve().is_relative_to(CACHE.resolve()) and not p.is_symlink(),
                    'Outside cache')
            if p.exists():
                require(p.is_file() and sha(p) == pins[k], 'Changed cached file '+k)
        prepare([(k, BUCKET+k, 2**21) for k in keys], lock, online)
    refs = gf.sources(online)
    modules = [gf._module(k, refs) for k in ('geometry', 'volume')]
    out.mkdir(parents=True)
    used, rows, display = set(), [], {}
    for chart in (CHARTS[:1] if demo else CHARTS):
        for rec, extra in scan(chart, out, *modules, allowed, used, demo):
            rows.append(rec)
            if extra:
                display[rec['key']] = extra
    pins = digest_list(CACHE, used)
    if not inventory:
        require(used <= allowed and digest_list(CACHE, allowed) == lock.read_text(),
                'Unexpected CT access or changed input')
        pins = lock.read_text()
    (out/filename).write_text(pins)
    report = dict(notice=NOTICE, totals=describe(rows), rows=rows)
    gm.save(out/'report.json', report)
    gm.save(out/'planes.json', {k: v['frames'] for k, v in display.items()})
    print(json.dumps(report['totals'], indent=2))
    payload = json.dumps(dict(rows=rows, display=display, tile=TILE),
                         separators=(',', ':'), allow_nan=False).replace('<', '\\u003c')
    template = HERE/'prize_natural.html'
    require(template.is_file(), "Missing viewer template")
    page = template.read_text()
    require(page.count('@@JSON@@') == 1, 'Template')
    (out/'index.html').write_text(page.replace('@@JSON@@', payload))
    names = [p.relative_to(out).as_posix() for p in out.rglob('*') if p.is_file()]
    (out/'manifest.sha256').write_text(digest_list(out, names))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('out', type=Path, help='Fresh directory for local CT views')
    cli.add_argument('--demo', action='store_true', help='Only PHerc. 814 gap 25')
    cli.add_argument('--online', action='store_true', help='Download pinned inputs first')
    cli.add_argument('--inventory', action='store_true',
                     help='Exploratory inventory of a different local cache')
    run(**vars(cli.parse_args()))
