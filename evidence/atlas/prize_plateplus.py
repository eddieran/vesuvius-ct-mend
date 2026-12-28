"""Frame-aware correction to a thin plate for square holes at two-voxel pitch."""

from functools import lru_cache

import numpy as np
from scipy.ndimage import map_coordinates

from prize_plateplus_curve import metric, oriented

NAMES = [
    "harmonic",
    "cubic",
    "anisotropic",
    "third",
    "oriented",
    "metric",
    "mend",
    "profile",
    "contrast",
]
GEOM = 6  # first six inputs need no CT


@lru_cache(maxsize=2)
def maps(side):
    """Uniform harmonic continuation and one-dimensional endpoint cubic weights."""
    if side not in (3, 5):
        raise ValueError("expected three or five")
    h = side + 4
    mat = np.diff(np.eye(h), axis=0)
    lap = np.kron(mat.T @ mat, np.eye(h)) + np.kron(np.eye(h), mat.T @ mat)
    gap = np.zeros((h, h), bool)
    gap[2:-2, 2:-2] = True
    m = gap.ravel()
    ext = np.linalg.solve(lap[m][:, m], -lap[m][:, ~m])
    u = np.arange(1, side + 1) / (side + 1)
    left = 1 - 3 * u**2 + 2 * u**3
    slope = (u - 2 * u**2 + u**3) * (side + 1)
    weights = np.stack((-slope, left + slope, (left + slope)[::-1], -slope[::-1]), 1)
    return ext, weights


def split(residual, normal):
    v = normal * (normal * residual).sum(1, keepdims=True)
    return [v, residual - v]


def profiles(grid, normal, mask, ct, origin):
    """Local least-squares normal shifts relative to nearest visible CT ray profiles."""
    if ct.shape != (128,) * 3 or ct.dtype != np.uint8:
        raise ValueError("expected a single CT tile")
    local = grid - np.asarray(origin)[::-1]
    depth = np.arange(-4, 5)
    ray = local[..., None, :] + normal[..., None, :] * depth[:, None]
    if ray.min() < 0 or ray.max() > 127:
        return np.zeros((2, mask.sum(), 3))
    s = map_coordinates(ct, ray[..., ::-1].T, order=1, output=float).T
    d = np.sum((np.argwhere(mask)[:, None] - np.argwhere(~mask)) ** 2, axis=2)
    weights = (d + 0.5) ** -2
    weights /= weights.sum(1, keepdims=True)
    ref = weights @ s[~mask]
    diff = ref - s[mask]
    shift = (ref[:, 2:] - ref[:, :-2] + s[mask][:, 2:] - s[mask][:, :-2]) * 0.25
    values = []
    for residual in [diff, diff - diff.mean(1, keepdims=True)]:
        step = (residual[:, 1:-1] * shift).sum(1) / ((shift**2).sum(1) + 50)
        values.append(normal[mask] * np.clip(step, -1, 1)[:, None])
    return values


def design(a, xyz, ct, origin):
    a = np.asarray(a, dtype=float)
    if a.shape != (13, 13, 3) or not np.isfinite(a).all():
        raise ValueError("invalid window")
    missing = a[..., 0] < 0
    side = int(missing.sum() ** 0.5)
    start = (13 - side) // 2
    if (
        side not in (3, 5)
        or not missing[start:-start, start:-start].all()
        or missing.sum() != side**2
        or np.any(a[missing] != -1)
        or np.any(a[~missing] < 0)
    ):
        raise ValueError("invalid mask")
    plate, mend, dense = (np.asarray(xyz[k]) for k in ("plate", "mend", "dense"))
    for p in (plate, mend, dense):
        if p.shape != (side**2, 3) or not np.isfinite(p).all() or p.min() < 0:
            raise ValueError("bad estimate")
    # The third-order worker output already includes a tenth of CT Mend.
    third = (dense - 0.1 * mend) / 0.9
    boundary = start - 2
    grid = a[boundary:-boundary, boundary:-boundary].copy()
    mask = grid[..., 0] < 0
    grid[mask] = plate
    v, u = np.gradient(grid, axis=(0, 1))
    n = np.cross(u, v)
    norm = np.linalg.norm(n, axis=-1, keepdims=True)
    if norm.min() < 1e-6:
        raise ValueError("collapsed grid")
    n /= norm
    ext, cubic = maps(side)
    laplace = ext @ grid[~mask]
    axis = []
    strength = []
    for b in (grid, grid.transpose(1, 0, 2)):
        axis.append(np.einsum("ij,kjl->kil", cubic, b[2:-2, [0, 1, -2, -1]]))
        strength.append(np.mean(np.diff(b, n=2, axis=1) ** 2) + 1e-4)
    row, col = axis[0].reshape(-1, 3), axis[1].transpose(1, 0, 2).reshape(-1, 3)
    anisotropy = (strength[1] - strength[0]) / sum(strength)
    channels = []
    for delta in (
        laplace - plate,
        (row + col) / 2 - plate,
        anisotropy * (row - col) / 2,
        third - plate,
        oriented(grid, mask, n),
        metric(grid, mask),
        mend - plate,
    ):
        channels.extend(split(delta, n[mask]))
    channels.extend(profiles(grid, n, mask, ct, origin))
    return np.stack(channels, axis=-1)


def fit(x, y, ridge=0.01):
    """Fit a common coefficient across XYZ, with robust reweighting per vertex."""
    if (
        x.ndim != 3
        or x.shape[:2] != y.shape
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("invalid residuals")
    shape = y.shape
    h = x.reshape(-1, x.shape[-1])
    scale = np.maximum(np.sqrt((h**2).mean(0)), 1e-4)
    h = h / scale
    weight = np.ones(len(h))
    for _ in range(5):
        lhs = h.T * weight
        beta = np.linalg.solve(
            lhs @ h + ridge * len(h) * np.eye(h.shape[1]), lhs @ y.ravel()
        )
        err = np.linalg.norm((h @ beta).reshape(shape) - y, axis=1)
        weight = np.repeat(np.minimum(1, 0.4 / (err + 1e-10)), shape[1])
    return beta / scale


def improve(plate, x, weight):
    w = np.asarray(weight)
    if w.shape not in ((GEOM * 2,), (2 * GEOM + 4,)) or not np.isfinite(w).all():
        raise ValueError("invalid correction")
    v = x[..., : len(w)] @ w
    unit = np.maximum(1, np.linalg.norm(v, axis=1, keepdims=True) / 0.5)
    return np.asarray(plate) + v / unit
