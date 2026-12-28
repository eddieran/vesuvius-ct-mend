"""Masked test positions on two additional physical scrolls, selected without CT."""

import json
from itertools import product

import numpy as np
from scipy import ndimage

from mend import invalid, read_mesh
from repair_sites import bounds, region
from sources import BUCKET, CACHE, ROOT, prepare

DOC = ROOT / "docs/folds"
TARGETS = (0.25, 0.7, 0.9, 0.97, 0.995)
VOLUMES = json.loads((DOC / "volumes.json").read_text())


def mesh(name):
    return read_mesh(CACHE / VOLUMES[name]["mesh"])[0]


def variation(grid, radius):
    """Ring two steps outside the hole. Even centered stencils stay outside."""
    dy, dx = np.gradient(grid.astype(float), axis=(0, 1))
    n = np.cross(dx, dy)
    n /= np.maximum(1.0e-8, np.linalg.norm(n, axis=-1, keepdims=True))
    outer = 2 * radius + 5
    k = np.ones((outer, outer))
    k[1:-1, 1:-1] = 0
    avg = ndimage.convolve(n, (k / k.sum())[..., None], mode="constant")
    return 1 - np.linalg.norm(avg, axis=-1)


def plan(name, grid):
    ranked = {}
    for radius in (7, 5, 3):
        valid = ndimage.minimum_filter(
            ~invalid(grid), size=2 * (radius + 7) + 1, mode="constant"
        )
        spread = variation(grid, radius)
        candidates = np.argwhere(valid)
        order = np.argsort(spread[valid], kind="stable")
        ranked[radius] = candidates[order]
    selected = []
    occupied = []
    for group in reversed(range(len(TARGETS))):
        q = TARGETS[group]
        for j, r in enumerate((7, 5, 3)):
            kind = ("disc", "tear", "square")[(group + j) % 3]
            ranks = ranked[r]
            target = q * (len(ranks) - 1)
            for ix in np.argsort(abs(np.arange(len(ranks)) - target), kind="stable"):
                y, x = map(int, ranks[ix])
                if any(
                    max(abs(y - s["y"]), abs(x - s["x"])) <= r + s["radius"] + 14
                    for s in selected
                ):
                    continue
                row = dict(
                    name=name,
                    y=y,
                    x=x,
                    radius=r,
                    kind=kind,
                    quantile=q,
                    rank=int(ix),
                    eligible=len(ranks),
                )
                obs, hidden = region(grid, row)
                obs[hidden] = -1
                lo, hi = bounds(obs)
                if any(np.all((a < hi) & (lo < b)) for a, b in occupied):
                    continue
                selected.append(row)
                occupied.append((lo, hi))
                break
            else:
                raise ValueError(f"No separate site for {name} at {q}, radius {r}")
    return sorted(selected, key=lambda row: row["quantile"])


def objects(rows):
    items = {}
    grids = {}
    for row in rows:
        name = row["name"]
        vol = VOLUMES[name]["volume"]
        if name not in grids:
            grids[name] = mesh(name)
            for key in ("meta.json", "x.tif", "y.tif", "z.tif"):
                items[VOLUMES[name]["mesh"] + "/" + key] = 4 * 2**20
            for key in (".zattrs", "0/.zarray"):
                items[vol + "/" + key] = 65536
        obs, m = region(grids[name], row)
        obs[m] = -1
        lo, hi = bounds(obs)
        for z, y, x in product(
            *(range(a // 128, (b - 1) // 128 + 1) for a, b in zip(lo, hi, strict=True))
        ):
            items[f"{vol}/0/{z}/{y}/{x}"] = 128**3
    return items


def inputs(online=False):
    lock = DOC / "inputs.sha256"
    sizes = {
        name: 4 * 2**20 if "/segments/" in name else 65536 if "/." in name else 128**3
        for name in (s.split("  ")[1] for s in lock.read_text().splitlines())
    }
    prepare([(n, BUCKET + n, v) for n, v in sizes.items()], lock, online)
    rows = json.loads((DOC / "sites.json").read_text())
    if sizes != objects(rows):
        raise ValueError("CT file set changed")
    return rows


if __name__ == "__main__":
    rows = [r for name in VOLUMES for r in plan(name, mesh(name))]
    print(json.dumps(rows, indent=2))
