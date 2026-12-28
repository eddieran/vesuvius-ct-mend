"""Deterministic geometry-only masks for testing CT-assisted TIFXYZ repair."""

import json
from itertools import product

import numpy as np
from PIL import Image
from scipy import ndimage

from curvature import SEGMENTS
from sources import CACHE, CT, ROOT

DOC = ROOT / "docs/repair"


def volumes():
    return {
        **json.loads((DOC / "volumes.json").read_text()),
        **{
            name: {"volume": CT, "mesh": seg.mesh, "micron": 9.362}
            for name, seg in SEGMENTS.items()
        },
    }


def grid(name):
    folder = CACHE / volumes()[name]["mesh"]
    m = np.stack([np.array(Image.open(folder / (c + ".tif"))) for c in "xyz"], -1)
    if m.dtype != np.float32 or not np.isfinite(m).all():
        raise ValueError("Expected finite float32 TIFXYZ")
    return m


def footprint(radius, kind):
    t = radius + 2
    y, x = np.mgrid[-t : t + 1, -t : t + 1]
    box = np.maximum(abs(y), abs(x)) <= radius
    if kind == "square":
        return box
    if kind == "disc":
        return x * x + y * y <= (radius + 0.25) ** 2
    if kind == "tear":
        return box & (np.abs(1.7 * y - 0.9 * x - 1.5 * np.sin(x)) <= radius * 0.85)
    raise ValueError(kind)


def region(mesh, row):
    a, b, r = row["y"], row["x"], row["radius"] + 2
    values = mesh[a - r : a + r + 1, b - r : b + r + 1].copy()
    hidden = footprint(row["radius"], row["kind"])
    if values.shape[:2] != hidden.shape or (values < 0).any():
        raise ValueError("Invalid support")
    return values, hidden


def bounds(visible):
    # Fixed CT extent from the observed perimeter alone, no hidden XYZ.
    pts = visible[(visible >= 0).all(-1)][:, ::-1]
    return (np.floor(pts.min(0)).astype(int) - 38, np.ceil(pts.max(0)).astype(int) + 40)


def ct_keys(name, lo, hi):
    volume = volumes()[name]["volume"]
    return {
        f"{volume}/0/{z}/{y}/{x}": 128**3
        for z, y, x in product(
            *(range(i // 128, (j - 1) // 128 + 1) for i, j in zip(lo, hi))
        )
    }


def objects(rows):
    items = {}
    meshes = {}
    for row in rows:
        name = row["name"]
        if name not in meshes:
            meshes[name] = grid(name)
            v = volumes()[name]
            for k in ("x.tif", "y.tif", "z.tif", "meta.json"):
                items[v["mesh"] + "/" + k] = 2**21
            for k in ("0/.zarray", ".zattrs"):
                items[v["volume"] + "/" + k] = 65536
        visible, mask = region(meshes[name], row)
        visible[mask] = -1
        items.update(ct_keys(name, *bounds(visible)))
    return items


def plan(name, n=12):
    m = grid(name)
    ok = (m >= 0).all(-1)
    result = []
    occupied = []
    for i in range(n):
        # Four quantiles per size and each shape once per quantile on the full plan.
        size, q = i % 3, i // 3
        r = (7, 5, 3)[size]
        kind = ("disc", "tear", "square")[(q + size) % 3]
        t = r + 2
        support = ndimage.minimum_filter(
            ok.astype(np.uint8), size=2 * t + 1, mode="constant"
        )
        dy, dx = np.gradient(m.astype(float), axis=(0, 1))
        normal = np.cross(dx, dy)
        normal /= np.maximum(1.0e-6, np.linalg.norm(normal, axis=-1, keepdims=True))
        # Stratify on the intact mesh before masking. The central differences
        # for the ring can include the outermost node of the prospective hole.
        ring = np.ones((2 * t - 1, 2 * t - 1), bool)
        ring[1:-1, 1:-1] = False
        avg = ndimage.convolve(
            normal, ring[..., None].astype(float) / ring.sum(), mode="constant"
        )
        spread = 1 - np.linalg.norm(avg, axis=-1)
        choices = np.argwhere(support)
        ranks = np.argsort(spread[support > 0], kind="stable")
        target = (0.12, 0.42, 0.70, 0.93)[q]
        if n < 12:
            target = (0.2, 0.5, 0.85, 0.96)[(i + 1) % 4]
        for rank in sorted(
            range(len(ranks)), key=lambda j: abs(j - target * len(ranks))
        ):
            y, x = map(int, choices[ranks[rank]])
            row = {
                "name": name,
                "y": y,
                "x": x,
                "radius": r,
                "kind": kind,
                "quantile": target,
            }
            if any(
                max(abs(y - s["y"]), abs(x - s["x"])) <= r + s["radius"] + 5
                for s in result
            ):
                continue
            v, mask = region(m, row)
            v[mask] = -1
            lo, hi = bounds(v)
            if any(np.all((a < hi) & (lo < b)) for a, b in occupied):
                continue
            occupied.append((lo, hi))
            result.append(row)
            break
        else:
            raise ValueError("Insufficient separation")
    return result


def registered(part):
    if part not in ("dev", "holdout"):
        raise ValueError("Unknown cohort")
    all_rows = json.loads((DOC / (part + ".json")).read_text())
    return all_rows[3:] if part == "dev" else all_rows


if __name__ == "__main__":
    for label, rows in [
        ("dev", plan("w035", 6) + plan("w043", 6)),
        ("holdout", plan("PHerc0211") + plan("PHerc0841")),
    ]:
        if rows != json.loads((DOC / (label + ".json")).read_text()):
            raise ValueError("Sampling plan has changed")
        print(label, len(registered(label)), "verified")
