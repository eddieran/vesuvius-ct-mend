"""Second generation CT-guided fold repair. Keep the first solver unchanged."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.sparse.linalg import spsolve

import mend
from sheet_repair import (
    bending,
    constraints,
    estimate,
    integrate,
    normals,
    safeguards,
    slab,
    thin_plate,
)


def direction_prior(cut):
    """Anisotropic clamped bending in material coordinates, with fixed two-ring data."""
    seed = np.ascontiguousarray(thin_plate(np.asarray(cut, dtype=float)))
    h, w = seed.shape[:2]
    m = (cut[..., 0] < 0).ravel()
    if not m.any():
        raise ValueError("An interior hole is required")
    energy = []
    for axis in (1, 0):
        curvature = np.sum(np.diff(seed, 2, axis=axis) ** 2, axis=-1)
        pads = [(1, 1) if i == axis else (0, 0) for i in range(2)]
        energy.append(gaussian_filter(np.pad(curvature, pads, mode="edge"), 4.0))
    # Reduce the fairing penalty across a bend while retaining continuity along it.
    # Reciprocal row scalings keep the mixed second derivative unchanged.
    gain = np.clip(((energy[0] + 9) / (energy[1] + 9)) ** 0.75, 1 / 8, 8)
    weights = np.r_[
        1 / gain[:, 1:-1].ravel(), gain[1:-1].ravel(), np.ones((h - 1) * (w - 1))
    ]
    op = bending((h, w)).multiply(weights[:, None]).tocsr()
    part = op[:, m]
    xyz = seed.reshape(-1, 3)
    xyz[m] += spsolve((part.T @ part).tocsc(), -part.T @ (op @ xyz))
    return seed


def curvature_level(seed):
    values = np.concatenate(
        [np.linalg.norm(np.diff(seed, 2, axis=k), axis=-1).ravel() for k in (0, 1)]
    )
    return float(np.quantile(values, 0.95))


def refine(seed, mask, ct, origin, amount):
    strength = 2 + 3 * amount
    rho = 0.5 + 0.35 * amount
    frame = normals(seed)[mask]
    data, ops = slab(seed, mask, ct, origin)
    eq = constraints(data, window=6, band=3)
    first = integrate(seed, mask, ops, eq, strength=0.75 * strength)
    delta = np.sum((first[mask] - seed[mask]) * frame, -1)
    data, _ = slab(first, mask, ct, origin)
    second = constraints(data, window=7 - amount, band=3)
    combined = [
        ((1 - rho) * s + rho * (t + op @ delta), (1 - rho) * u + rho * v)
        for (s, u), (t, v), op in zip(eq, second, ops, strict=True)
    ]
    surface = integrate(seed, mask, ops, combined, strength=strength)
    return surface, safeguards(seed, surface, mask, ops, combined, first)


def solve(cut, ct, origin):
    """Return a candidate and both reference-free ablations for the same masked grid."""
    original, v1info, _ = estimate(
        cut, ct, origin
    )  # also validates shape, support, pitch and CT
    mask = cut[..., 0] < 0
    start = direction_prior(cut)
    level = curvature_level(start)
    amount = float(np.clip((level - 6) / 6, 0, 1))
    pred, info = refine(start, mask, ct, origin, amount)
    info.update(
        curvature_p95=level,
        ct_boost=amount,
        change_from_v1=float(np.linalg.norm((pred - original)[mask], axis=-1).max()),
    )
    if not np.isfinite(pred).all() or np.any(pred[mask] < 0):
        raise ValueError("Invalid CT-guided estimate")
    return (
        pred.astype("f"),
        info,
        {"v1": original, "v1_info": v1info, "seed": start.astype("f")},
    )


def repair(folder, volume, dest, at):
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    if any(dest.resolve().is_relative_to(p.resolve()) for p in (folder, volume)):
        raise ValueError("Write outside both inputs")
    grid, meta = mend.read_mesh(folder)
    crop, hidden = mend.select(grid, at)
    cut = grid[crop].copy()
    cut[hidden] = -1
    lo, hi = mend.bounds(cut)
    ct = mend.read_ct(volume, lo, hi)
    result, info, _ = solve(cut, ct, lo)
    if info["reject"]:
        raise ValueError("No candidate exported: " + ", ".join(info["reject"]))
    out = grid.copy()
    out[crop][hidden] = result[hidden]
    data = {
        "method": "CT Mend v2",
        "status": "Review in CT. Layer identity is unverified.",
        "at": list(at),
        "voxel_bounds_zyx": [lo.tolist(), hi.tolist()],
        "input_hashes": {
            f: mend.checksum(folder / f)
            for f in ("x.tif", "y.tif", "z.tif", "meta.json")
        },
        "ct_sha256": hashlib.sha256(ct.tobytes()).hexdigest(),
        "diagnostics": info,
    }
    mend.export(dest, out, meta["scale"], data)
    return data


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("mesh", "volume", "output"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--at", nargs=2, type=int, required=True, metavar=("ROW", "COL"))
    args = cli.parse_args()
    print(json.dumps(repair(args.mesh, args.volume, args.output, args.at), indent=2))
