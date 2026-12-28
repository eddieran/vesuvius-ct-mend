"""Second registered w035 grid. Keep the published lattice and physical scale."""

import json
from itertools import product

import numpy as np
from PIL import Image

import ink_bridge_sites as first
import mend
from geometry import MESH
from sources import CACHE, CT, SURFACE

MESH2 = MESH.replace(".tifxyz", "-t2.tifxyz")
SURFACE2 = SURFACE.replace(".zarr", "-t2.zarr")
STEP = 0.048780741975823265
SHAPE = (283, 255)
ORIGINAL_SITES = first.sites
CANVAS = (5801, 5227)


def grid():
    path = CACHE / MESH2
    meta = json.loads((path / "meta.json").read_text())
    if (
        meta["scale"] != [STEP, STEP]
        or meta["format"] != "tifxyz"
        or meta["type"] != "seg"
    ):
        raise ValueError("Changed t2 metadata")
    planes = []
    for k in "xyz":
        with Image.open(path / (k + ".tif")) as f:
            if f.size != SHAPE[::-1] or f.mode != "F":
                raise ValueError("Wrong T2 mesh")
            planes.append(np.asarray(f))
    return np.stack(planes, axis=-1)


def sites():
    return [
        {**r, "y": round(r["y"] * STEP / 0.05), "x": round(r["x"] * STEP / 0.05)}
        for r in ORIGINAL_SITES()
    ]


def masks():
    tags = np.zeros(SHAPE, np.uint8)
    for r in sites():
        tags[first.box(r, 0)][first.stencil(r["shape"])] = r["index"] + 1
    for r in sites():
        if not np.array_equal(
            tags[first.box(r, 4)] > 0, np.pad(first.stencil(r["shape"]), 4)
        ):
            raise ValueError("Overlapping support")
    return tags


def tilebox(y, x):
    lo = np.floor(np.array([y, x]) * STEP).astype(int) - 1
    hi = np.floor((np.array([y, x]) + 128) * STEP).astype(int) + 3
    return tuple(map(slice, lo, hi))


def masked():
    g = grid()
    if any(mend.invalid(g[tilebox(y, x)]).any() for y, x in first.tiles()):
        raise ValueError("Invalid ROI")
    g[masks() > 0] = -1
    return g


def keys():
    g = masked()
    raw = set()

    def add(cut):
        if mend.invalid(cut).all():
            return
        lo, hi = mend.bounds(cut)
        for idx in product(
            *(range(a, b + 1) for a, b in zip(lo // 128, (hi - 1) // 128, strict=True))
        ):
            raw.add(CT + "/0/" + "/".join(map(str, idx)))

    for r in sites():
        add(g[first.box(r, 2)])
    for y, x in first.tiles():
        add(g[tilebox(y, x)])
    return sorted(raw)
