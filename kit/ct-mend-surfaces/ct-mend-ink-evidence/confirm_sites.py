"""Frozen 2.1 test silhouettes, selected on visible rim geometry only."""

import json
from itertools import product
from pathlib import Path

import numpy as np
from scipy import ndimage

import mend
from repair_sites import footprint
from sources import CACHE

DOC = Path(__file__).resolve().parent / "docs/confirmation"
# Interleave two regular controls at each radius with eight real silhouettes.
# Large masks go first, small irregular masks fill the remaining windows.
SCHEDULE = (
    ("disc7", 0.995),
    ("gap5", 0.70),
    ("tear7", 0.25),
    ("gap3", 0.97),
    ("square5", 0.90),
    ("disc5", 0.70),
    ("square3", 0.25),
    ("tear3", 0.97),
    ("gap2", 0.25),
    ("gap4", 0.995),
    ("gap7", 0.90),
    ("gap1", 0.70),
    ("gap8", 0.97),
    ("gap6", 0.25),
)


def stencil(label):
    if label.startswith("gap"):
        lines = json.loads((DOC / "shapes.json").read_text())[label]
        m = np.array([list(row) for row in lines]) == "x"
    else:
        m = footprint(int(label[-1]), label[:-1])[2:-2, 2:-2]
        y, x = np.nonzero(m)
        m = m[y.min() : y.max() + 1, x.min() : x.max() + 1]
    if not m[tuple(np.array(m.shape) // 2)]:
        raise ValueError("Unmasked center")
    return m


def window(grid, row, rings=4):
    m = stencil(row["shape"])
    lo = np.array([row["y"], row["x"]]) - np.array(m.shape) // 2 - rings
    hi = lo + np.array(m.shape) + 2 * rings
    if (lo < 0).any() or (hi > grid.shape[:2]).any():
        raise ValueError("Outside support")
    ref = grid[tuple(map(slice, lo, hi))].copy()
    if mend.invalid(ref).any():
        raise ValueError("Incomplete support")
    return ref, np.pad(m, rings)


def normals(grid):
    v, u = np.gradient(grid.astype(float), axis=(0, 1))
    n = np.cross(u, v)
    return n / np.maximum(1.0e-10, np.linalg.norm(n, axis=-1, keepdims=True))


def variation(n, size):
    # Only normals two nodes outside the bounding rectangle. The finite
    # differences at those sites do not use any of the masked coordinates.
    kernel = np.ones(tuple(np.array(size) + 4))
    kernel[1:-1, 1:-1] = 0
    avg = ndimage.correlate(n, (kernel / kernel.sum())[..., None], mode="constant")
    return 1 - np.linalg.norm(avg, axis=-1)


def select(name, spec):
    grids = [mend.read_mesh(CACHE / p)[0] for p in spec["meshes"]]
    ns = [normals(g) for g in grids]
    masks = [~mend.invalid(g) for g in grids]
    rows = []
    supports = []
    for j, (label, target) in enumerate(SCHEDULE):
        core = stencil(label)
        size = np.array(core.shape) + 8
        choices = []
        scores = []
        for ix, (n, valid) in enumerate(zip(ns, masks, strict=True)):
            ok = ndimage.minimum_filter(valid, size=tuple(size), mode="constant")
            ids = np.argwhere(ok)
            if not len(ids):
                continue
            scores.append(variation(n, core.shape)[ok])
            choices.append(np.column_stack((np.full(len(ids), ix), ids)))
        if not scores:
            continue
        choices = np.concatenate(choices)
        vals = np.concatenate(scores)
        ranked = np.argsort(vals, kind="stable")
        distance = abs(np.arange(len(vals)) - target * (len(vals) - 1))
        for rank in np.argsort(distance, kind="stable"):
            k = ranked[rank]
            ix, y, x = map(int, choices[k])
            start = np.array([y, x]) - size // 2
            stop = start + size
            if any(
                ix == q and np.all((a < stop) & (start < b))
                for q, a, b, _, _ in supports
            ):
                continue
            row = {
                "name": name,
                "mesh": ix,
                "y": y,
                "x": x,
                "shape": label,
                "target": target,
                "rank": int(rank),
                "count": len(ranked),
                "variation": float(vals[k]),
                "slot": j,
            }
            cut, m = window(grids[ix], row, 2)
            cut[m] = -1
            lo, hi = mend.bounds(cut)
            if any(np.all((a < hi) & (lo < b)) for _, _, _, a, b in supports):
                continue
            rows.append(row)
            supports.append((ix, start, stop, lo, hi))
            break
    return rows


def objects(spec, rows):
    keys = {}
    v = spec["volume"]
    for k in (".zattrs", "0/.zarray"):
        keys[v + "/" + k] = 65536
    for mesh in spec["meshes"]:
        for k in ("meta.json", "x.tif", "y.tif", "z.tif"):
            keys[mesh + "/" + k] = 16 * 2**20
    grids = [mend.read_mesh(CACHE / mesh)[0] for mesh in spec["meshes"]]
    for row in rows:
        cut, m = window(grids[row["mesh"]], row, 2)
        cut[m] = -1
        lo, hi = mend.bounds(cut)
        if (lo < 0).any() or np.prod(hi - lo) > 160e6:
            raise ValueError("CT extent outside limits")
        for z, y, x in product(
            *(range(a // 128, (b - 1) // 128 + 1) for a, b in zip(lo, hi, strict=True))
        ):
            keys[f"{v}/0/{z}/{y}/{x}"] = 128**3
    return keys


if __name__ == "__main__":
    config = json.loads((DOC / "objects.json").read_text())
    chosen = [r for name, spec in config.items() for r in select(name, spec)]
    if chosen != json.loads((DOC / "sites.json").read_text()):
        raise ValueError("Plans differ")
    print("Confirmed", len(chosen), "positions")
