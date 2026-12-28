"""Replay PHerc0139 July-style rasterization on valid, interior TIFXYZ patches.

This mode targets consistency with archived bytes. It does not change the mesh.
See docs/curvature.md for assumptions and historical source links.
"""
from itertools import product

import numpy as np

from curvature import axis
from geometry import grid_frame, trilinear

OFFSETS = (np.arange(28, dtype=np.float32) - 13.5)[:, None, None, None]


def fma32(a, b, c):
    """Approximate one float32 multiply-add rounding with a float64 intermediate."""
    return (np.float64(a) * np.float64(b) + np.float64(c)).astype(np.float32)


def raster32(start, *, fused=False):
    # Tile coordinates in the older renderer include a four-pixel working halo.
    step = np.float32(.05)
    first = np.float32(np.float32(start + .5)*step - 4*float(step))
    offsets = np.arange(4, 132, dtype=np.float32)
    return fma32(offsets, step, first) if fused else first + offsets*step


def linear_frame(mesh, u, v, emulate=False):
    """Bilinear centers and nearest vertex normals from centered differences."""
    if (min(u.min(), v.min()) < 1 or u.max() >= mesh.shape[1]-2
            or v.max() >= mesh.shape[0]-2):
        raise ValueError("Incomplete stencil")
    i, j = np.meshgrid(u.astype(int), v.astype(int))
    a = (u - np.floor(u))[None, :, None]
    b = (v - np.floor(v))[:, None, None]

    def blend(left, right, t):
        if emulate:
            return fma32(left, 1-t, right*t)
        return left*(1-t) + right*t

    p = blend(blend(mesh[j, i], mesh[j, i+1], a),
              blend(mesh[j+1, i], mesh[j+1, i+1], a), b)
    i, j = np.meshgrid(np.floor(u+.5).astype(int), np.floor(v+.5).astype(int))
    du = mesh[j, i+1] - mesh[j, i-1]
    dv = mesh[j+1, i] - mesh[j-1, i]
    if emulate:
        n = -fma32(np.roll(du, -1, -1), np.roll(dv, 1, -1),
                   -np.roll(du, 1, -1)*np.roll(dv, -1, -1))
        for _ in range(2):  # normalize at the vertex, then on the sampling ray
            x, y, z = np.moveaxis(n, -1, 0)
            length = np.sqrt(fma32(z, z, fma32(x, x, y*y)))
            if np.any(length < 1e-8):
                raise ValueError("Degenerate vertex frame")
            n *= (1 / length)[..., None]
    else:
        n = -np.cross(du, dv)
        length = np.linalg.norm(n, axis=-1, keepdims=True)
        if np.any(length < 1e-8):
            raise ValueError("Degenerate vertex frame")
        n /= length
    if not np.isfinite(p).all() or not np.isfinite(n).all():
        raise ValueError("Non-finite mesh")
    return p, n


def sample32(ct, zyx):
    """Trilinear sampling in X, Y, Z order, using absolute float32 coordinates."""
    base = np.floor(zyx).astype(int)
    if base.min() < 0 or np.any(base+1 >= ct.shape):
        raise ValueError("Out-of-bounds CT sample")
    iz, iy, ix = np.moveaxis(base, -1, 0)
    fz, fy, fx = np.moveaxis(zyx - np.floor(zyx), -1, 0)

    def blend(a, b, t):
        return fma32(t, b-a, a)

    def row(z, y):
        a = ct[iz+z, iy+y, ix].astype(np.float32)
        b = ct[iz+z, iy+y, ix+1].astype(np.float32)
        return blend(a, b, fx)

    def plane(z):
        return blend(row(z, 0), row(z, 1), fy)

    return blend(plane(0), plane(1), fz).clip(0, 255).astype(np.uint8)


def render(mesh, y, x, ct, lo, *, fused_raster=False):
    """No reference required. Use full-resolution aligned 128x128 tiles only."""
    if mesh.dtype != np.float32 or ct.dtype != np.uint8 or y % 128 or x % 128:
        raise ValueError("Expected aligned float32 TIFXYZ and uint8 CT")
    u, v = raster32(x, fused=fused_raster), raster32(y, fused=fused_raster)
    support = mesh[int(v.min())-1:int(v.max())+3, int(u.min())-1:int(u.max())+3]
    if not np.isfinite(support).all() or np.any(support < 0):
        raise ValueError("Invalid grid support")
    p, n = linear_frame(mesh, u, v, emulate=True)
    coords = fma32(n, OFFSETS, p)[..., ::-1]
    return sample32(ct, coords - lo.astype(np.float32))


def variants(mesh, y, x, ct, lo):
    """Factorial bits P (position), N (normal), Q (floor vs nearest)."""
    u, v = axis(x), axis(y)
    cubic, analytic = grid_frame(mesh, u, v)
    linear, nearest = linear_frame(mesh.astype(float), u, v)
    results = {}
    for i, j in product(range(2), repeat=2):
        p, n = (cubic, linear)[i], (analytic, nearest)[j]
        coords = (p + OFFSETS*n)[..., ::-1]
        values = trilinear(ct, coords - lo).clip(0, 255)
        results[f"{i}{j}0"] = np.rint(values).astype(np.uint8)
        results[f"{i}{j}1"] = values.astype(np.uint8)
    results["archive"] = render(mesh, y, x, ct, lo)
    return results
