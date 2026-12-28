"""Geometry-only sampling plan for two PHerc.139 9.362 µm grids."""
from dataclasses import dataclass
from itertools import product
import json

import numpy as np
from PIL import Image

from geometry import MESH, SIZE, grid_frame
from sources import CACHE, CT, SURFACE, BUCKET, WEIGHTS


@dataclass(frozen=True)
class Segment:
    mesh: str
    surface: str
    height: int
    width: int


SEGMENTS = {
    "w035": Segment(MESH, SURFACE, 5820, 5240),
    "w043": Segment("PHerc0139/segments/20260112000000-w043_2026011217/mesh/20260112000000-on-20250728140407-9.362um.tifxyz",
                    "PHerc0139/segments/20260112000000-w043_2026011217/surface-volumes/9.362um-1.2m-113keV-volume-20250728140407.zarr", 6120, 8120),
}
QUANTILES = (.05, .15, .25, .30, .38, .46, .54, .62, .70, .80, .90, .97)
BANDS = ("low", "mid", "high")
ANCHORS = [dict(segment="w035", y=y, x=2560, band="anchor") for y in (2816, 2944)]


def load_mesh(seg):
    folder = CACHE / seg.mesh
    meta = json.loads((folder / "meta.json").read_text())
    if meta["format"] != "tifxyz" or not np.allclose(meta["scale"], [.05, .05], atol=1e-8, rtol=0):
        raise ValueError("Expected 20-voxel grid")
    planes = []
    for axis in "xyz":
        with Image.open(folder / f"{axis}.tif") as img:
            if img.mode != "F" or img.size != (seg.width // 20, seg.height // 20):
                raise ValueError("Expected float32 XYZ aligned with render")
            planes.append(np.asarray(img))
    return np.stack(planes, axis=-1)


def axis(start, stride=1):
    return (start + .5 + np.arange(0, SIZE, stride)) * float(np.float32(.05))


def curvature(p, n):
    """Root mean squared Frobenius norm of the shape operator, in mm^-1."""
    dp = np.stack(np.gradient(p * .009362, axis=(0, 1)), axis=-2)
    dn = np.stack(np.gradient(n, axis=(0, 1)), axis=-2)
    g = dp @ dp.swapaxes(-1, -2)
    h = dn @ dn.swapaxes(-1, -2)
    det = g[..., 0, 0]*g[..., 1, 1] - g[..., 0, 1]**2
    area = np.sqrt(np.maximum(det, 0)) / (.009362 * 4)**2
    if np.min(area) < .25 or np.max(area) > 4 or not np.isfinite(area).all():
        raise ValueError("Invalid local area")
    norm2 = (g[..., 0, 0]*h[..., 1, 1] + g[..., 1, 1]*h[..., 0, 0]
             - 2*g[..., 0, 1]*h[..., 0, 1]) / det
    return float(np.sqrt(np.maximum(norm2, 0).mean()))


def choose(name, mesh):
    seg = SEGMENTS[name]
    candidates = []
    counts = dict(tiles=0, prior=0, invalid=0)
    for y, x in product(range(0, seg.height-SIZE+1, SIZE), range(0, seg.width-SIZE+1, SIZE)):
        counts["tiles"] += 1
        if name == "w035" and 2432-256 <= y < 3456+256 and 2048-256 <= x < 3072+256:
            counts["prior"] += 1
            continue
        try:
            # Include the far edge in the support check, even if not on the step-4 grid.
            u, v = axis(x), axis(y)
            grid_frame(mesh, np.r_[u[::4], u[-1]], np.r_[v[::4], v[-1]])
            p, n = grid_frame(mesh, u[::4], v[::4])
            candidates.append((curvature(p, n), y, x))
        except ValueError:
            counts["invalid"] += 1
    candidates.sort()
    counts["eligible"] = len(candidates)
    rows = []
    for i, q in enumerate(QUANTILES):
        order = sorted(range(len(candidates)), key=lambda j: abs(j - q*(len(candidates)-1)))
        for rank in order:
            k, y, x = candidates[rank]
            if rank * 3 // len(candidates) != i // 4:
                continue
            if all((r["y"]-y)**2 + (r["x"]-x)**2 >= 384**2 for r in rows):
                rows.append(dict(segment=name, band=BANDS[i//4], y=y, x=x, target=q,
                                 rank=rank, curvature=round(k, 8)))
                break
        else:
            raise ValueError("Insufficient spatial coverage")
    return counts, rows


def plan():
    sites, counts = [], {}
    for name, seg in SEGMENTS.items():
        counts[name], rows = choose(name, load_mesh(seg))
        sites.extend(rows)
    return dict(family_id="PHerc0139", counts=counts, sites=sites, anchors=ANCHORS)


def box(mesh, y, x):
    """Conservative half-open CT bounds enclosing both interpolants and offsets."""
    p, _ = grid_frame(mesh, axis(x), axis(y))
    u, v = axis(x).astype(int), axis(y).astype(int)
    corners = mesh[v[0]:v[-1]+2, u[0]:u[-1]+2]
    pts = np.concatenate((p.reshape(-1, 3), corners.reshape(-1, 3)))[:, ::-1]
    lo = np.floor(pts.min(0) - 14).astype(int)
    hi = np.floor(pts.max(0) + 14).astype(int) + 2
    if lo.min() < 0 or (hi > (20974, 6621, 6621)).any():
        raise ValueError("Sampling support exceeds volume")
    return lo, hi


def objects(protocol):
    keys = {CT + "/.zattrs": 65536, CT + "/0/.zarray": 65536}
    for name, seg in SEGMENTS.items():
        for suffix in ("meta.json", "x.tif", "y.tif", "z.tif"):
            keys[f"{seg.mesh}/{suffix}"] = 2**21
        for suffix in (".zattrs", "0/.zarray"):
            keys[f"{seg.surface}/{suffix}"] = 65536
        mesh = load_mesh(seg)
        for site in protocol["sites"] + protocol["anchors"]:
            if site["segment"] != name:
                continue
            y, x = site["y"], site["x"]
            keys[f"{seg.surface}/0/0/{y//128}/{x//128}"] = 28*128**2
            lo, hi = box(mesh, y, x)
            for z, row, col in product(*(range(a//128, (b-1)//128+1) for a, b in zip(lo, hi))):
                keys[f"{CT}/0/{z}/{row}/{col}"] = 128**3
    yield "seed42.pth", WEIGHTS, 138360039
    for key, size in sorted(keys.items()):
        yield key, BUCKET + key, size
