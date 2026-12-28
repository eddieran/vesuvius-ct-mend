"""Sparse L0 sampling of a native 128-pixel tile plus 64 pixels on each edge."""
from itertools import product

import numpy as np

from archive_render import OFFSETS, fma32, linear_frame, raster32


def _axis(start):
    if not isinstance(start, (int, np.integer)) or start < 128 or start % 128:
        raise ValueError("Expected an interior aligned 128-pixel origin")
    # Each native tile has a separate float32 origin and rounding history.
    a, b, c = (raster32(start + k, fused=True) for k in (-128, 0, 128))
    return np.concatenate((a[64:], b, c[:64])) - np.float32((start + 74)//20 - 8)


def _strips(grid, row):
    if (grid.shape != (17, 17, 3) or grid.dtype != np.float32
            or not np.isfinite(grid).all() or (grid < 0).any() or (grid == 0).all(-1).any()):
        raise ValueError("Expected a complete 17 by 17 float32 XYZ chart")
    v, u = (_axis(row[k]) for k in ("y", "x"))
    p, n = linear_frame(grid, u, v, emulate=True)
    for j in range(0, 256, 16):
        sl = slice(j, j + 16)
        rays = fma32(n[sl], OFFSETS, p[sl])[..., ::-1]
        if not np.isfinite(rays).all() or rays.min() < 0 or rays.max() >= 2**24 - 1:
            raise ValueError("Invalid L0 sample coordinates")
        base = rays.astype(np.int32)
        yield sl, np.moveaxis(base, -1, 0), np.moveaxis(rays - base.astype("f"), -1, 0)


def _codes(z, y, x):
    # Three 17-bit block coordinates cover the exact integer range of float32.
    return ((z.astype("i8") >> 7) << 34) | ((y.astype("i8") >> 7) << 17) | (x >> 7)


def _key(code):
    return "/".join(str((int(code) >> shift) & 131071) for shift in (34, 17, 0))


def required(grid, row) -> set[str]:
    """Include an adjacent block only where a trilinear corner crosses its face."""
    keys = set()
    for _, base, _ in _strips(grid, row):
        keys.update(map(_key, np.unique(_codes(*base))))
        edge = (base & 127) == 127
        for delta in product((0, 1), repeat=3):
            if not any(delta):
                continue
            touched = np.logical_and.reduce([edge[k] for k, d in enumerate(delta) if d])
            if touched.any():
                keys.update(map(_key, np.unique(_codes(*(a[touched] + d
                            for a, d in zip(base, delta))))))
    return keys


def render(grid, row, get) -> np.ndarray:
    """Read each required raw ZYX block once, preserving sample32's X/Y/Z blend order."""
    blocks = {}

    def corner(z, y, x):
        codes = _codes(z, y, x)
        offset = ((z & 127) << 14) | ((y & 127) << 7) | (x & 127)
        values = np.empty(z.shape, dtype="f")
        for code in np.unique(codes):
            if code not in blocks:
                key = _key(code)
                try:
                    raw = get(key)
                except (KeyError, FileNotFoundError) as exc:
                    raise FileNotFoundError(key) from exc
                if raw is None:
                    raise FileNotFoundError(key)
                if len(raw) != 128**3:
                    raise ValueError("Invalid raw CT block " + key)
                blocks[code] = np.frombuffer(raw, dtype="u1")
            take = codes == code
            values[take] = blocks[code][offset[take]]
        return values

    def mix(a, b, f):
        return fma32(f, b - a, a)

    result = np.empty((28, 256, 256), dtype="u1")
    for sl, (z, y, x), (fz, fy, fx) in _strips(grid, row):
        layers = []
        for iz in (z, z + 1):
            lower = mix(corner(iz, y, x), corner(iz, y, x + 1), fx)
            upper = mix(corner(iz, y + 1, x), corner(iz, y + 1, x + 1), fx)
            layers.append(mix(lower, upper, fy))
        result[:, sl] = mix(*layers, fz).clip(0, 255).astype("u1")
    return result
