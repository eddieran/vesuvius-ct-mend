"""Piecewise planar chart and co-registered section geometry for local CT review."""

from itertools import product

import numpy as np

PITCH = 20
SHIFTS = (-4, 0, 4)
HEIGHTS = (-12, 0, 12)
RADIUS = 128


def unit(vec):
    n = np.linalg.norm(vec, axis=-1, keepdims=True)
    if not np.isfinite(n).all() or np.any(n < 1.0e-9):
        raise ValueError("Undefined chart normal")
    return vec / n


def weights(shape, pitch=PITCH):
    """Sample at subcell centers. The first triangle owns its shared edge."""
    h, w = shape
    if type(pitch) is not int or pitch < 1 or min(h, w) < 2:
        raise ValueError("Invalid dimensions")
    y, x = np.ogrid[: pitch * (h - 1), : pitch * (w - 1)]
    return (
        y // pitch,
        x // pitch,
        (y % pitch + 0.5) / pitch,
        (x % pitch + 0.5) / pitch,
        (y % pitch + x % pitch + 1 <= pitch),
    )


def interpolate(data, coef):
    i, j, t, s, first = coef
    t, s = t[..., None], s[..., None]
    a = data[i, j]
    b = data[i, j + 1]
    c = data[i + 1, j]
    d = data[i + 1, j + 1]
    return np.where(
        first[..., None],
        a + (b - a) * s + (c - a) * t,
        d + (b - d) * (1 - t) + (c - d) * (1 - s),
    )


def surface(grid, pitch=PITCH):
    g = np.asarray(grid, dtype=np.float64)
    if g.ndim != 3 or g.shape[-1] != 3 or not np.isfinite(g).all() or g.min() < 0:
        raise ValueError("Invalid surface")
    dv, du = np.gradient(g, axis=(0, 1))
    coeff = weights(g.shape[:2], pitch)
    return interpolate(g, coeff), unit(interpolate(unit(-np.cross(du, dv)), coeff))


def label_pixels(tags, pitch=PITCH):
    i, j, t, s, first = weights(tags.shape, pitch)
    a, b, c, d = tags[i, j], tags[i, j + 1], tags[i + 1, j], tags[i + 1, j + 1]
    touched = np.maximum(np.maximum(b, c), np.where(first, a, d))
    core = tags[i + (t >= 0.5), j + (s >= 0.5)]
    return touched, core


def areas(grid, tags, micron):
    g = np.asarray(grid, dtype=np.float64)
    if tags.shape != g.shape[:2] or not np.isfinite(micron) or micron <= 0:
        raise ValueError("Invalid metric scale")
    total = change = 0.0
    for sl in ((slice(None, -1), slice(None, -1)), (slice(1, None), slice(1, None))):
        x = g[sl]
        tri = np.cross(g[1:, :-1] - x, g[:-1, 1:] - x)
        mm2 = np.linalg.norm(tri, axis=2) * 0.5 * (micron / 1000) ** 2
        if not np.isfinite(mm2).all() or np.any(mm2 <= 0):
            raise ValueError("Invalid triangle")
        touched = (tags[sl] != 0) | (tags[1:, :-1] != 0) | (tags[:-1, 1:] != 0)
        total += float(mm2.sum())
        change += float(mm2[touched].sum())
    return {"total_mm2": total, "changed_mm2": change}


def centers(grid, tags):
    out = {}
    for i in sorted(set(tags.flat) - {0}):
        ij = np.argwhere(tags == i)
        index = np.argmin(np.linalg.norm(ij - ij.mean(0), axis=1))
        out[str(i)] = np.rint(grid[tuple(ij[index])]).astype(int).tolist()
    return out


def ranges(a, b):
    return product(
        *(range(int(x) // 128, int(y) // 128 + 1) for x, y in zip(a, b, strict=True))
    )


def required(grid, centerlist):
    """Conservative chunk union. Each cell is convex within its four-corner box."""
    g = np.asarray(grid, dtype=float)[..., ::-1]
    boxes = np.stack([g[:-1, :-1], g[:-1, 1:], g[1:, :-1], g[1:, 1:]])
    lo = np.floor(boxes.min(0) - max(map(abs, SHIFTS))).astype(int)
    hi = np.floor(boxes.max(0) + max(map(abs, SHIFTS))).astype(int) + 1
    keys = set()
    for a, b in zip(lo.reshape(-1, 3), hi.reshape(-1, 3), strict=True):
        keys.update(ranges(a, b))
    for x, y, z in centerlist:
        for offset in HEIGHTS:
            keys.update(
                ranges(
                    (z + offset, y - RADIUS, x - RADIUS),
                    (z + offset, y + RADIUS, x + RADIUS),
                )
            )
    return {"/".join(map(str, k)) for k in keys}
