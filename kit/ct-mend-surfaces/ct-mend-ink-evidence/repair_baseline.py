"""SciPy baseline for the geometry-only objective of villa @ 9adb258d7171.

Reference: volume-cartographer/core/src/InpaintSurface.cpp, inpaintSurfaceHoles
with unit=0. We solve its four-neighbour harmonic initialization directly and
use SciPy trust-region least squares with analytic derivatives. This is an
independent implementation, not Ceres or the prediction-guided VC3D tracer.
"""
import numpy as np
from scipy import ndimage, sparse
from scipy.optimize import least_squares
from scipy.sparse.linalg import spsolve


def _links(shape):
    grid = np.arange(np.prod(shape)).reshape(shape)
    for size in (2, 3):
        yield np.concatenate([
            np.lib.stride_tricks.sliding_window_view(g, size, axis=1).reshape(-1, size)
            for g in (grid, grid.T)
        ])


def _harmonic(points, holes, edges):
    """Solve the discrete Dirichlet problem for XYZ with the observed rim fixed."""
    i, j = edges.T
    ones = np.ones(len(edges))
    lap = sparse.csr_matrix((np.r_[ones, ones, -ones, -ones],
                             (np.r_[i, j, i, j], np.r_[i, j, j, i])),
                            shape=(len(points), len(points)))[holes]
    points[holes] = spsolve(lap[:, holes], -(lap[:, ~holes] @ points[~holes]))


def _equations(points, holes, edges, triples, step):
    """Length-ratio and one-minus-cosine residuals and sparse XYZ Jacobian."""
    # Omit residuals depending solely on constants, as in a reduced solve.
    edges = edges[holes[edges].any(axis=1)]
    triples = triples[holes[triples].any(axis=1)]
    i, j = edges.T
    a, b, c = triples.T
    count = len(edges) + len(triples)
    ids = np.full(len(points), -1)
    ids[holes] = np.arange(holes.sum())
    col = ids[np.concatenate((edges.ravel(), triples.ravel()))]
    row = np.repeat(np.arange(count), np.r_[np.full(len(i), 2), np.full(len(a), 3)])
    used = col >= 0
    rows = np.repeat(row[used], 3)
    cols = (3 * col[used, None] + np.arange(3)).ravel()

    def system(x, jac=False):
        points[holes] = x.reshape(-1, 3)
        d = points[i] - points[j]
        r = np.linalg.norm(d, axis=1)
        safe = np.where(r > 0, r, 1.)
        u, v = points[b] - points[a], points[c] - points[b]
        m, n = np.linalg.norm(u, axis=1), np.linalg.norm(v, axis=1)
        valid = (m > 1e-12) & (n > 1e-12)
        m, n = np.where(valid, m, 1.), np.where(valid, n, 1.)
        u, v = u / m[:, None], v / n[:, None]
        cos = np.sum(u*v, axis=1)
        if not jac:
            length = np.where(r == 0, -1., np.maximum(step/safe, r/step) - 1.)
            return np.r_[length, np.where(valid, 1.-cos, 0.)]

        factor = np.where(r < step, -step/safe**2, 1./step)
        edge_grad = d * (factor / safe)[:, None]
        du = ((cos[:, None]*u - v) / m[:, None]) * valid[:, None]
        dv = ((cos[:, None]*v - u) / n[:, None]) * valid[:, None]
        grad = np.concatenate((np.stack([edge_grad, -edge_grad], axis=1).reshape(-1, 3),
                               np.stack([-du, du-dv, dv], axis=1).reshape(-1, 3)))
        return sparse.csr_matrix((grad[used].ravel(), (rows, cols)), shape=(count, x.size))

    return system


def _solve(roi, invalid):
    edges, triples = _links(invalid.shape)
    holes = invalid.ravel()
    pts = roi.reshape(-1, 3).astype(float)
    i, j = edges[~holes[edges].any(axis=1)].T
    lengths = np.linalg.norm(pts[i]-pts[j], axis=1)
    # The reference uses nth_element, i.e. the upper median for an even count.
    mid = len(lengths) // 2
    step = np.partition(lengths, mid)[mid] if len(lengths) else 1.
    _harmonic(pts, holes, edges)
    system = _equations(pts, holes, edges, triples, step if step > 0 else 1.)
    fit = least_squares(system, pts[holes].ravel(), jac=lambda x: system(x, True),
                        x_scale="jac", ftol=1e-6, xtol=1e-8, gtol=1e-10,
                        max_nfev=2000)
    if not fit.success or not np.isfinite(fit.x).all():
        raise RuntimeError(f"Surface repair failed: {fit.message}")
    pts[holes] = fit.x.reshape(-1, 3)
    return pts.reshape(roi.shape)


def inpaint(points):
    """Return a copy with interior holes filled. A missing cell has X=-1 or a nonfinite XYZ."""
    if points.ndim != 3 or points.shape[-1] != 3 or not np.issubdtype(points.dtype, np.floating):
        raise ValueError("Expected floating-point H x W x 3 XYZ")
    out = points.copy()
    if not points.size:
        return out
    invalid = (points[..., 0] == -1) | ~np.isfinite(points).all(axis=-1)
    labels, _ = ndimage.label(invalid, structure=np.ones((3, 3)))
    for k, bbox in enumerate(ndimage.find_objects(labels), 1):
        if any(s.start == 0 or s.stop == n for s, n in zip(bbox, invalid.shape)):
            continue
        roi = tuple(slice(max(0, s.start-2), min(n, s.stop+2)) for s, n in zip(bbox, invalid.shape))
        # The upstream ROI treats all invalid cells as variables, even in a nearby
        # component. Only write the component being repaired, never outer padding.
        filled = _solve(points[roi], invalid[roi])
        mask = labels[roi] == k
        out[roi][mask] = filled[mask]
    return out
