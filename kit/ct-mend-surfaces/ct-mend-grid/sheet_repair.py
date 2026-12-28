"""Recover missing interior TIFXYZ vertices using local CT sheet orientations."""

import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.linalg import spsolve


def bending(shape):
    """Discretization of integral |f_xx|² + 2|f_xy|² + |f_yy|² on a regular grid."""
    h, w = shape

    def d(n, order):
        kernel = [-1.0, 1.0] if order == 1 else [1.0, -2.0, 1.0]
        return sparse.diags(kernel, np.arange(order + 1), shape=(n - order, n))

    return sparse.vstack(
        [
            sparse.kron(sparse.eye(h), d(w, 2)),
            sparse.kron(d(h, 2), sparse.eye(w)),
            2**0.5 * sparse.kron(d(h, 1), d(w, 1)),
        ],
        format="csr",
    )


def thin_plate(points):
    """Clamped linear minimum-bending extension with two known rings."""
    missing = points[..., 0] < 0
    if not missing.any():
        return points.astype(float)
    if (
        not np.isfinite(points).all()
        or min(points.shape[:2]) < 5
        or missing[:2].any()
        or missing[-2:].any()
        or missing[:, :2].any()
        or missing[:, -2:].any()
    ):
        raise ValueError("Expected a finite two-vertex rim")
    mat = bending(missing.shape)
    sub = mat[:, missing.ravel()]
    filled = points.astype(float)
    filled[missing] = 0
    rhs = -sub.T @ (mat @ filled.reshape(-1, 3))
    filled[missing] = spsolve((sub.T @ sub).tocsc(), rhs)
    return filled


def unit(a):
    z = np.linalg.norm(a, axis=-1, keepdims=True)
    if not (z > 1e-7).all():
        raise ValueError("Collapsed tangent frame")
    return a / z


def normals(points):
    v, u = np.gradient(points, axis=(0, 1))
    return unit(np.cross(u, v))


def lattice_edges(mask):
    ids = np.arange(mask.size).reshape(mask.shape)
    pairs = np.vstack(
        [np.c_[a[:, :-1].ravel(), a[:, 1:].ravel()] for a in (ids, ids.T)]
    )
    return pairs[mask.ravel()[pairs].any(1)].T


def basis(length, samples):
    """Catmull-Rom value and derivative matrices in grid units, along one axis."""
    u = np.arange(samples * (length - 3), dtype=float) / samples + 1 + 0.5 / samples
    rows = np.repeat(np.arange(len(u)), 4)
    cols = (np.floor(u).astype(int)[:, None] + np.arange(-1, 3)).ravel()
    t = u - np.floor(u)
    w = np.stack(
        [
            -t + 2 * t * t - t**3,
            2 - 5 * t * t + 3 * t**3,
            t + 4 * t * t - 3 * t**3,
            -t * t + t**3,
        ],
        axis=1,
    )
    d = np.stack(
        [
            -1 + 4 * t - 3 * t * t,
            -10 * t + 9 * t * t,
            1 + 8 * t - 9 * t * t,
            -2 * t + 3 * t * t,
        ],
        axis=1,
    )
    return tuple(
        sparse.csr_matrix((0.5 * a.ravel(), (rows, cols)), shape=(len(u), length))
        for a in (w, d)
    )


def slab(seed, mask, ct, origin, samples=10, depth=12):
    """Sample a curved CT slab once. Interpolation weights are shared with the solver."""
    h, w = mask.shape
    y, dy = basis(h, samples)
    x, dx = basis(w, samples)
    grid = seed.reshape(-1, 3)
    coords = sparse.kron(y, x, format="csr") @ grid
    dv = sparse.kron(dy, x, format="csr")
    du = sparse.kron(y, dx, format="csr")
    n = unit(np.cross(du @ grid, dv @ grid))
    shape = (y.shape[0], x.shape[0], depth * 2 + 1)
    rays = (
        coords[:, None, :] + np.arange(-depth, depth + 1)[None, :, None] * n[:, None, :]
    )[..., ::-1] - origin
    if (rays < 0).any() or (rays > np.array(ct.shape) - 1).any():
        raise ValueError("Insufficient CT around curved seed")
    data = ndimage.map_coordinates(
        ct, np.moveaxis(rays, -1, 0), order=1, output=np.float32
    )
    return data.reshape(shape), [a[:, mask.ravel()] for a in (dv, du)]


def constraints(unrolled, samples=10, sigma=2.0, window=5.0, band=6.0):
    """Differential brightness constraints on the two tangents in the surface chart."""
    pitch = 20.0 / samples
    smooth = ndimage.gaussian_filter(unrolled, (sigma / pitch, sigma / pitch, sigma))
    gy, gx, gz = np.gradient(smooth, pitch, pitch, 1.0)
    z = np.arange(gz.shape[-1]) - gz.shape[-1] // 2
    weight = np.exp(-0.5 * (z / band) ** 2).astype("f")
    weight[[0, -1]] = 0
    weight /= weight.sum()

    def inner(a, b):
        return ndimage.gaussian_filter((a * b) @ weight, window / pitch)

    coeff = inner(gz, gz)
    eq = []
    for g in (gy, gx):
        cov, var = inner(g, gz), inner(g, g)
        # Best-fit normal of the local (tangent, depth) intensity gradients.
        norm = np.hypot(coeff - var, 2 * cov)
        gap = norm / np.maximum(1e-6, coeff + var)
        slope = -2 * cov / np.maximum(1e-6, norm + coeff - var)
        w = gap**2 * np.clip(1.8 - 2 * abs(slope), 0.0, 1.0)
        # A purely tangential gradient has no identifiable depth slope.
        # When var >= coeff, |slope| is at least one or the ratio is 0/0.
        w[var >= coeff] = 0.0
        eq.append((np.clip(slope, -0.65, 0.65).ravel() * 20, w.ravel()))
    return eq


def integrate(
    seed, mask, gradients, eq, samples=10, strength=1, robust=4.0, ridge=0.01
):
    h = bending(mask.shape)[:, mask.ravel()]
    prior = h.T @ h + ridge * sparse.eye(mask.sum())
    q = np.zeros(mask.sum())
    for _ in range(3):
        a = prior.copy()
        rhs = np.zeros_like(q)
        for op, (s, w) in zip(gradients, eq):
            weights = strength * w / (samples**2 * np.hypot(1.0, (op @ q - s) / robust))
            wa = op.T.multiply(weights).tocsr()
            a = a + wa @ op
            rhs += wa @ s
        q = spsolve(a.tocsc(), rhs)
    out = seed.copy()
    out[mask] += normals(seed)[mask] * q[:, None]
    return out


def estimate(cut, ct, origin):
    """Predict an enclosed gap. Return the proposal, diagnostics and ablations.

    This is a candidate for human review. An empty rejection list does not
    certify the physical sheet identity. This function never sees reference XYZ.
    """
    cut = np.asarray(cut, dtype=np.float64)
    origin = np.asarray(origin)
    if (
        cut.ndim != 3
        or cut.shape[-1] != 3
        or origin.shape != (3,)
        or ct.ndim != 3
        or ct.dtype != np.uint8
        or not np.isfinite(origin).all()
    ):
        raise ValueError("Expected XYZ grid, uint8 ZYX CT and ZYX origin")
    mask = (cut < 0).any(-1)
    if (
        not mask.any()
        or not (cut[mask] == -1).all()
        or ndimage.label(mask, np.ones((3, 3)))[1] != 1
    ):
        raise ValueError("Expected one connected gap marked -1")
    if mask.sum() > 1024 or max(mask.shape) > 39:
        raise ValueError("Gap exceeds working limits")
    seed = thin_plate(cut)
    left, right = lattice_edges(~mask)
    observed = ~mask.ravel()[left] & ~mask.ravel()[right]
    steps = np.linalg.norm(
        (cut.reshape(-1, 3)[left] - cut.reshape(-1, 3)[right])[observed], axis=-1
    )
    if not 16 <= np.median(steps) <= 24:
        raise ValueError("Expected a grid with nominal spacing of 20 voxels")
    frame = normals(seed)[mask]
    d, ops = slab(seed, mask, ct, origin)
    eq = constraints(d, window=6, band=3)
    first = integrate(seed, mask, ops, eq, strength=1.5)
    initial = np.sum((first[mask] - seed[mask]) * frame, -1)
    # Re-sample in the new frame, then pull residual slopes back to the original
    # variables. The first measurement retains half the vote to limit drift.
    d2, _ = slab(first, mask, ct, origin)
    refined = constraints(d2, window=7, band=3)
    merged = [
        (0.5 * (s0 + s1 + op @ initial), 0.5 * (w0 + w1))
        for (s0, w0), (s1, w1), op in zip(eq, refined, ops, strict=True)
    ]
    out = integrate(seed, mask, ops, merged, strength=2.0)
    info = safeguards(seed, out, mask, ops, merged, first)
    return (
        out.astype(np.float32),
        info,
        {"plate": seed.astype(np.float32), "pass1": first.astype(np.float32)},
    )


def safeguards(seed, out, mask, ops, eq, first):
    """Geometry and CT evidence checks for candidate export, never truth checks."""
    i, j = lattice_edges(mask)
    v = out.reshape(-1, 3)
    lengths = np.linalg.norm(v[j] - v[i], axis=1)
    support = [w[np.diff(op.indptr) > 0] for op, (_, w) in zip(ops, eq)]

    # Test both triangles of every affected quad, not just the central normal.
    def triangles(a):
        p, q, r, s = a[:-1, :-1], a[1:, :-1], a[:-1, 1:], a[1:, 1:]
        return np.stack([np.cross(q - p, r - p), np.cross(r - s, q - s)])

    a, b = triangles(seed), triangles(out)
    align = np.sum(unit(a) * unit(b), axis=-1)
    stats = {
        "nodes": int(mask.sum()),
        "support": float(np.mean(np.concatenate(support))),
        "min_step": float(lengths.min()),
        "max_step": float(lengths.max()),
        "max_move": float(np.linalg.norm(out[mask] - seed[mask], axis=1).max()),
        "max_update": float(np.linalg.norm(out[mask] - first[mask], axis=1).max()),
        "min_cos": float(align.min()),
        "min_area": float(np.linalg.norm(b, axis=-1).min()),
    }
    reject = []
    if stats["support"] < 0.20:
        reject.append("low CT support")
    if stats["min_step"] < 9 or stats["max_step"] > 33 or stats["min_area"] < 80:
        reject.append("irregular grid")
    if stats["min_cos"] < 0.72:
        reject.append("large rotation")
    if stats["max_move"] > 14 or stats["max_update"] > 4:
        reject.append("unstable displacement")
    stats["reject"] = reject
    return stats
