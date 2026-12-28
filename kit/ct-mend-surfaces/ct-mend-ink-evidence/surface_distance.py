"""Symmetric masked vertex-to-surface distances on complete XYZ grids.

The samples are vertices, equally weighted. This is neither a surface integral
nor a test of material correspondence or sheet identity.
"""

import numpy as np
from scipy.spatial import cKDTree


def _dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def _squared(points, triangles):
    """Squared distances for aligned point/triangle pairs, including collapsed faces."""
    a, b, c = triangles.transpose(1, 0, 2)
    normal = np.cross(b - a, c - a)
    length = np.hypot.reduce(normal, axis=1)
    inside = length > 0
    normal /= np.where(inside, length, 1.0)[:, None]
    best = np.full(len(points), np.inf)
    for start, end in ((a, b), (b, c), (c, a)):
        edge, offset = end - start, points - start
        # The normal component of offset cancels from this half-plane test.
        inside &= _dot(np.cross(edge, offset), normal) >= 0
        norm2 = _dot(edge, edge)
        t = _dot(offset, edge) / np.where(norm2 > 0, norm2, 1.0)
        residual = offset - t.clip(0, 1)[:, None] * edge
        best = np.minimum(best, _dot(residual, residual))
    # A collapsed triangle has no face interior. Its closed edges suffice.
    plane = _dot(points - a, normal) ** 2
    return np.where(inside, np.minimum(best, plane), best)


def _nearest(points, target):
    """Exact nearest face search. A bounding sphere excludes only impossible hits."""
    a, b = target[:-1, :-1], target[1:, :-1]
    c, d = target[:-1, 1:], target[1:, 1:]
    # Match sheet_repair.safeguards: each cell's shared edge runs from b to c.
    tri = np.stack((a, b, c, d, c, b), axis=2).reshape(-1, 3, 3)
    centers = tri.mean(axis=1)
    radii = np.linalg.norm(tri - centers[:, None], axis=2).max(axis=1)
    tree = cKDTree(centers)
    # The nearest centroid lies on a face and gives an upper bound U. A
    # better face's centroid must be within U + that face's radius.
    upper = tree.query(points)[0]
    scale = max(np.abs(points).max(), np.abs(target).max())
    slack = 32 * np.finfo(float).eps * scale
    result = np.empty(len(points))
    for start in range(0, len(points), 64):
        q = points[start : start + 64]
        bound = upper[start : start + len(q)] + slack
        hits = tree.query_ball_point(q, bound + radii.max(), return_sorted=True)
        i = np.repeat(np.arange(len(q)), [len(h) for h in hits])
        j = np.concatenate(hits)
        delta = centers[j] - q[i]
        use = _dot(delta, delta) <= (bound[i] + radii[j]) ** 2
        sq = _squared(q[i[use]], tri[j[use]])
        best = np.full(len(q), np.inf)
        np.minimum.at(best, i[use], sq)
        result[start : start + len(q)] = best
    return result


def score_surface(ref, pred, mask):
    """Compare aligned H x W x 3 XYZ meshes in their input units.

    Forward queries predicted masked vertices against the entire reference.
    Backward reverses these roles. The averaged SSE can be pooled over cases
    by summation followed by division by the total number of hidden vertices.
    """
    ref, pred, mask = map(np.asarray, (ref, pred, mask))
    if (
        ref.ndim != 3
        or ref.shape[-1] != 3
        or min(ref.shape[:2]) < 2
        or pred.shape != ref.shape
        or mask.shape != ref.shape[:2]
        or mask.dtype != bool
        or not mask.any()
    ):
        raise ValueError("Expected two XYZ grids and a nonempty boolean node mask")
    if any(m.dtype.kind not in "iuf" or not np.isfinite(m).all() for m in (ref, pred)):
        raise ValueError("Expected finite real coordinates throughout both grids")
    ref, pred = ref.astype(float, copy=False), pred.astype(float, copy=False)
    forward = _nearest(pred[mask], ref)
    backward = _nearest(ref[mask], pred)
    sse = float((forward.sum() + backward.sum()) / 2)
    if not np.isfinite(sse):
        raise ValueError("Surface distances could not be represented")
    return {
        "surface_sse": sse,
        "surface_rmse": (sse / len(forward)) ** 0.5,
        "forward_peak": float(np.sqrt(forward.max())),
        "backward_peak": float(np.sqrt(backward.max())),
    }
