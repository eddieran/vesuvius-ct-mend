"""Additional smoothness prior in the locally straighter sheet direction."""

from functools import lru_cache

import numpy as np


@lru_cache(maxsize=2)
def matrices(h):
    g = np.eye(h)
    d1, d2 = np.diff(g, axis=0), np.diff(g, n=2, axis=0)
    lap = np.vstack((np.kron(g, d2), np.kron(d2, g), np.sqrt(2) * np.kron(d1, d1)))
    I, c = g[1:-1], (g[2:] - g[:-2]) / 2
    Hess = np.stack((np.kron(I, d2), np.kron(c, c), np.kron(d2, I)), axis=1)
    return lap.T @ lap, Hess


def oriented(grid, m, normal):
    h = grid.shape[0]
    base, hess = matrices(h)
    a = grid.reshape(-1, 3)
    k = hess @ a
    n = normal[1:-1, 1:-1].reshape(-1, 3)
    k = np.einsum("ijk,ik->ij", k, n)
    curvature = k[:, (0, 1, 1, 2)].reshape(-1, 2, 2)
    tensor = (curvature @ curvature).mean(axis=0)
    ev, basis = np.linalg.eigh(tensor)
    strength = (ev[1] - ev[0]) / (ev[1] + ev[0] + 0.001)
    x, y = basis[:, 0]
    op = hess[:, 0] * x * x + 2 * hess[:, 1] * x * y + hess[:, 2] * y * y
    mat = base + 12.0 * strength**2 * op.T @ op
    b = m.ravel()
    q = np.linalg.solve(mat[b][:, b], -mat[b][:, ~b] @ (a[~b] - a.mean(0))) + a.mean(0)
    return q - a[b]


@lru_cache(maxsize=2)
def edges(h):
    g = np.eye(h)
    d = np.diff(g, axis=0)
    return np.vstack([np.kron(g, d), np.kron(d, g)])


def metric(grid, m):
    """One linearized correction toward the observed lattice edge lengths."""
    h = grid.shape[0]
    e = edges(h)
    base, _ = matrices(h)
    missing = m.ravel()
    visible = np.abs(e[:, missing]).sum(1) == 0
    direction = e @ grid.reshape(-1, 3)
    lengths = np.linalg.norm(direction, axis=1)
    direction /= np.maximum(1e-6, lengths[:, None])
    residual = np.empty_like(lengths)
    for k in range(2):
        ids = np.arange(len(lengths)) // (h * (h - 1)) == k
        residual[ids] = np.median(lengths[visible & ids]) - lengths[ids]
    linear = np.einsum(
        "ij,ik->ijk", e[~visible][:, missing], direction[~visible]
    ).reshape((~visible).sum(), -1)
    matrix = linear.T @ linear + 0.03 * np.kron(base[missing][:, missing], np.eye(3))
    return np.linalg.solve(matrix, linear.T @ residual[~visible]).reshape(-1, 3)
