"""CT Mend 2.2 experiment. Reduce weak-evidence moves and flag unstable shortening."""

import argparse
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates, median_filter
from scipy.optimize import minimize

import ct_mend
import mend
from natural_sites import discover
from repair_bench import manifest, write
from sheet_repair import bending, lattice_edges, normals, unit


def compression(grid, mask):
    """Mean relative shortening of touched edges, per material direction."""
    values = []
    for axis in (0, 1):
        lengths = np.linalg.norm(np.diff(grid.astype(float), axis=axis), axis=2)
        touched = (mask[1:] | mask[:-1]) if axis == 0 else (mask[:, 1:] | mask[:, :-1])
        outer = np.median(lengths[~touched])
        if not np.isfinite(outer) or outer <= 0:
            raise ValueError("Degenerate visible pitch")
        values.append(1.0 - np.mean(lengths[touched]) / outer)
    return float(np.mean(values))


def elastic_energy(seed, mask):
    """Quadratic plate energy with nonlinear stretching springs. Use visible rest lengths."""
    grid = seed.astype(float).reshape(-1, 3).copy()
    p = mask.ravel()
    idx = np.arange(mask.size).reshape(mask.shape)
    parts = []
    for ax in (idx, idx.T):
        parts.append((ax[:, :-1], ax[:, 1:], 30.0))
    for ax in (idx, idx[:, ::-1]):
        parts.append((ax[:-1, :-1], ax[1:, 1:], 7.5))
    pairs = []
    for a, b, w in parts:
        a, b = a.ravel(), b.ravel()
        touched = p[a] | p[b]
        lengths = np.linalg.norm(grid[a] - grid[b], axis=-1)
        target = float(np.median(lengths[~touched]))
        pairs.append(
            (
                a[touched],
                b[touched],
                np.full(touched.sum(), target),
                np.full(touched.sum(), w),
            )
        )
    a, b, rest, weight = map(np.concatenate, zip(*pairs, strict=True))
    op = bending(mask.shape)
    hess = (op.T @ op).tocsr()[p]
    init = grid[p].copy()
    g = hess @ grid
    mat = hess[:, p]

    def energy(x):
        d = x.reshape(-1, 3)
        grid[p] = init + d
        edge = grid[a] - grid[b]
        length = np.maximum(np.linalg.norm(edge, axis=1), 1.0e-8)
        residual = length - rest
        grad = weight * residual
        tangent = edge * (grad / length)[:, None]
        acc = np.zeros_like(grid)
        np.add.at(acc, a, tangent)
        np.add.at(acc, b, -tangent)
        bend = mat @ d
        return 0.5 * (np.dot(grad, residual) + np.sum(d * (bend + 2 * g))), (
            acc[p] + g + bend
        ).ravel()

    return energy


def relaxed(seed, mask):
    energy = elastic_energy(seed, mask)
    fit = minimize(
        energy,
        np.zeros(3 * int(mask.sum())),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 300, "gtol": 1.0e-5, "ftol": 1.0e-10},
    )
    out = seed.astype(float)
    out[mask] += fit.x.reshape(-1, 3)
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite alternative")
    return out, bool(fit.success)


def contrast(seed, ct, origin):
    """Range of 17 means through a 9 by 9 tangent patch. Work in small chunks."""
    seed = seed.astype(float)
    n = normals(seed)
    u = unit(np.gradient(seed, axis=1))
    v = np.cross(n, u)
    values = []
    t = np.mgrid[-8:9, -4:5, -4:5].reshape(3, -1).T
    frames = np.stack((n, u, v), axis=-2).reshape(-1, 3, 3)
    for i in range(0, len(frames), 64):
        xyz = seed.reshape(-1, 3)[i : i + 64, None, :] + t @ frames[i : i + 64]
        idx = xyz[..., ::-1] - origin
        if np.any(idx < 0) or np.any(idx > np.asarray(ct.shape) - 1):
            raise ValueError("Insufficient CT for contrast check")
        sample = map_coordinates(
            ct, np.moveaxis(idx, -1, 0), order=1, output=np.float32
        )
        values.extend(np.ptp(sample.reshape(len(idx), 17, 81).mean(-1), axis=-1))
    return np.array(values).reshape(seed.shape[:2])


def damp(seed, base, mask, profile):
    """Only attenuate substantial movement. Vary smoothly from 5 to 10 voxels."""
    shift = base.astype(float) - seed
    if not np.isfinite(profile).all() or (profile < 0).any():
        raise ValueError("Invalid normal range")
    gain = np.minimum(1.0, 3 * profile / max(1.0, float(np.median(profile[~mask]))))
    weak = 1.0 - 0.5 * (gain + median_filter(gain, size=3))
    progress = np.clip((np.linalg.norm(shift, axis=2) - 5.0) / 5.0, 0.0, 1.0)
    attenuation = weak * progress**2 * (3 - 2 * progress)
    candidate = base.copy()
    candidate[mask] = base[mask] - attenuation[mask, None] * shift[mask]
    return candidate


def safety(seed, trial, mask):
    """Inspect both triangles in every cell after the contrast update."""

    def faces(a):
        p, q, r, s = a[:-1, :-1], a[1:, :-1], a[:-1, 1:], a[1:, 1:]
        return np.stack([np.cross(q - p, r - p), np.cross(r - s, q - s)])

    i, j = lattice_edges(mask)
    v = trial.astype(float).reshape(-1, 3)
    lengths = np.linalg.norm(v[i] - v[j], axis=1)
    tri = faces(trial.astype(float))
    if (
        lengths.min() < 9
        or lengths.max() > 33
        or np.linalg.norm(tri, axis=-1).min() < 80
    ):
        return "irregular grid after attenuation"
    if np.min((unit(tri) * unit(faces(seed.astype(float)))).sum(-1)) < 0.72:
        return "large rotation after attenuation"
    return None


def adjust(seed, base, mask, ct, origin, original_reasons):
    if (
        mend.invalid(seed).any()
        or mend.invalid(base).any()
        or not np.array_equal(seed[~mask], base[~mask])
    ):
        raise ValueError("Expected complete proposals with identical support")
    reasons = list(original_reasons)
    trial = base.copy()
    motion = np.max(np.linalg.norm((base.astype(float) - seed)[mask], axis=1))
    if motion > 5.0:
        try:
            profile = contrast(seed, ct, origin)
        except ValueError:
            reasons.append("contrast probe unavailable")
        else:
            trial = damp(seed, base, mask, profile)
    change = float(np.linalg.norm((trial.astype(float) - base)[mask], axis=1).max())
    if change:
        why = safety(seed, trial, mask)
        if why:
            reasons.append(why)
    shrink = compression(trial, mask)
    disagreement = 0.0
    converged = None
    if shrink > 0.01:
        other, converged = relaxed(seed, mask)
        disagreement = float(np.max(np.linalg.norm((other - trial)[mask], axis=1)))
        if not converged:
            reasons.append("elastic check inconclusive")
        if disagreement > 10.0:
            reasons.append("compressed span with competing geometry")
    return trial, {
        "compression": shrink,
        "elastic_peak": disagreement,
        "elastic_converged": converged,
        "max_attenuation": change,
        "reject": reasons,
    }


def solve(cut, ct, origin):
    base, info, aux = ct_mend.solve(cut, ct, origin)
    mask = mend.invalid(cut)
    trial, diag = adjust(aux["seed"], base, mask, ct, origin, info["risk"]["reject"])
    if not np.array_equal(trial[~mask], cut[~mask]) or mend.invalid(trial).any():
        raise ValueError("Changed input or incomplete proposal")
    return trial, diag, base, info


def run(src, volume, dest, at=None, minimum=4):
    if any(dest.resolve().is_relative_to(p.resolve()) for p in (src, volume)):
        raise ValueError("Write outside inputs")
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    grid, meta = mend.read_mesh(src)
    positions = (
        [at] if at is not None else [s["at"] for s in discover(grid, minimum)["sites"]]
    )
    reports = dest / "reports"
    reports.mkdir(parents=True)
    write(
        reports / "plan.json",
        {
            "positions": positions,
            "hashes": {
                k: mend.checksum(src / k)
                for k in ("meta.json", "x.tif", "y.tif", "z.tif")
            },
        },
    )
    rows = []
    for i, rc in enumerate(positions, 1):
        sl, mask = mend.select(grid, rc)
        cut = grid[sl].copy()
        cut[mask] = -1
        row = {"at": rc, "accepted": False, "mesh": None, "nodes": int(mask.sum())}
        check = ct_mend.preflight(cut)
        if check["reason"]:
            row["unsupported"] = check["reason"]
        else:
            lo, hi = mend.bounds(cut)
            try:
                ct = mend.read_ct(volume, lo, hi)
            except ValueError as exc:
                if not str(exc).startswith("Missing or incomplete CT chunk"):
                    raise
                row["unsupported"] = "incomplete CT"
            else:
                trial, diag, _, old = solve(cut, ct, lo)
                row.update(
                    diagnostics=diag,
                    baseline=old,
                    accepted=not diag["reject"],
                    voxel_bounds_zyx=[lo.tolist(), hi.tolist()],
                )
                if row["accepted"]:
                    output = grid.copy()
                    output[sl][mask] = trial[mask]
                    row["mesh"] = f"gap-{i:02}.tifxyz"
                    mend.export(
                        dest / row["mesh"],
                        output,
                        meta["scale"],
                        {
                            "method": "CT Mend 2.2 experimental",
                            "review": "Check continuity against CT before use.",
                            **row,
                        },
                    )
        rows.append(row)
        write(reports / f"gap-{i:02}.json", row)
    write(
        reports / "metrics.json",
        {"method": "CT Mend 2.2 experimental", "results": rows},
    )
    (dest / "manifest.sha256").write_text(manifest(dest))
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ["src", "volume", "dest"]:
        cli.add_argument(k, type=Path)
    scope = cli.add_mutually_exclusive_group(required=True)
    scope.add_argument("--all", action="store_true")
    scope.add_argument("--at", type=int, nargs=2, metavar=("ROW", "COL"))
    args = cli.parse_args()
    result = run(args.src, args.volume, args.dest, args.at)
    print(sum(r["accepted"] for r in result), "of", len(result))
    if not any(r["accepted"] for r in result):
        raise SystemExit(2)
