"""Local edge tensor ablation. No unrolled slab or correction re-sampling."""

import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.linalg import spsolve

from sheet_repair import bending, lattice_edges, normals, unit


def probe(points, mask, ct, origin, size=8, depth=7, sigma=1.15):
    """Estimate slope along each edge from a local structure tensor in a CT slab."""
    i, j = lattice_edges(mask)
    p = points.reshape(-1, 3)
    n = normals(points).reshape(-1, 3)
    e = p[j] - p[i]
    length = np.linalg.norm(e, axis=-1)
    along = unit(e)
    across = unit(np.cross(n[i] + n[j], along))
    up = np.cross(along, across)
    center = (p[i] + p[j]) * 0.5
    basis = np.stack([across, along, up], axis=1)
    r = np.arange(-size, size + 1)
    z = np.arange(-depth, depth + 1)
    local = np.stack(np.meshgrid(r, r, z, indexing="ij"), axis=-1)
    tensors = []
    for k in range(0, len(i), 32):
        # Coordinates in XYZ in the global level-0 volume.
        xyz = (local.reshape(-1, 3) @ basis[k : k + 32]) + center[k : k + 32, None, :]
        coords = xyz[..., ::-1] - origin
        if (coords < 0).any() or np.any(coords > np.array(ct.shape) - 1):
            raise ValueError("Insufficient CT context")
        cube = ndimage.map_coordinates(
            ct, np.moveaxis(coords, -1, 0), order=1, output=np.float32
        ).reshape(-1, *local.shape[:3])
        cube = ndimage.gaussian_filter(cube, (0, sigma, sigma, sigma))
        g = np.stack(np.gradient(cube, axis=(1, 2, 3)), -1)[:, 2:-2, 2:-2, 2:-2]
        g = g.reshape(len(cube), -1, 3)
        tensors.append(g.transpose(0, 2, 1) @ g)
    eig, axes = np.linalg.eigh(np.concatenate(tensors))
    vec = axes[:, :, 2]
    coherence = (eig[:, 2] - eig[:, 1]) / np.maximum(eig[:, 2], 1.0e-6)
    slope = -vec[:, 1] * np.sign(vec[:, 2]) / np.maximum(abs(vec[:, 2]), 0.7)
    # Keep ambiguous, oblique or flat slabs from steering the sheet.
    confidence = coherence**2 * np.clip((abs(vec[:, 2]) - 0.65) / 0.25, 0, 1)
    return slope * length, confidence


def lift(seed, mask, change, weight, strength=4, ridge=0.01):
    """Integrate measured normal increments on the grid with fixed boundary values."""
    i, j = lattice_edges(mask)
    idx = np.arange(len(i))
    inc = sparse.csr_matrix(
        (np.tile([-1.0, 1.0], len(i)), (np.repeat(idx, 2), np.c_[i, j].ravel())),
        shape=(len(i), mask.size),
    )
    inc = inc[:, mask.ravel()]
    h = bending(mask.shape)[:, mask.ravel()]
    w = sparse.diags(weight * strength)
    a = h.T @ h + inc.T @ w @ inc + ridge * sparse.eye(mask.sum())
    shift = spsolve(a.tocsc(), inc.T @ (w @ change))
    out = seed.copy()
    out[mask] += normals(seed)[mask] * shift[:, None]
    return out
