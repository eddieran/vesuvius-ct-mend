"""CT Mend v3. A masked-rim stress test and a bounded normal correction."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.sparse.linalg import spsolve

import fold_mend
import mend
from sheet_repair import bending, constraints, lattice_edges, normals, slab, unit


def preflight(cut):
    """Mirror the CT extent and grid spacing requirements before loading CT."""
    missing = cut[..., 0] < 0
    i, j = lattice_edges(~missing)
    visible = ~(missing.ravel()[i] | missing.ravel()[j])
    xyz = cut.reshape(-1, 3).astype(float)
    pitch = np.median(np.linalg.norm((xyz[i] - xyz[j])[visible], axis=-1))
    lo, hi = mend.bounds(cut)
    reasons = []
    if not 16 <= pitch <= 24:
        reasons.append("median observed edge outside [16,24] voxels")
    if (lo < 0).any() or np.prod((hi - lo).astype(float)) > 160e6:
        reasons.append("CT extent outside input limits")
    return {"pitch": float(pitch), "reason": ", ".join(reasons)}


def predict_rim(cut, wide):
    """Withhold the complete union of the original gap and its 4-neighbor rim.

    No samples in wide are used, even to set the ghost boundary. The free
    thin plate determines exterior slopes where only one real ring remains.
    """
    xyz = np.ascontiguousarray(cut, dtype=float).reshape(-1, 3).copy()
    xyz[wide.ravel()] = 0
    op = bending(wide.shape)
    sub = op[:, wide.ravel()]
    xyz[wide.ravel()] = spsolve((sub.T @ sub).tocsc(), -sub.T @ (op @ xyz))
    t = np.pad(xyz.reshape(cut.shape), ((1, 1), (1, 1), (0, 0)), mode="edge")
    t[:, 0] = 2 * t[:, 1] - t[:, 2]
    t[:, -1] = 2 * t[:, -2] - t[:, -3]
    t[0] = 2 * t[1] - t[2]
    t[-1] = 2 * t[-2] - t[-3]
    t[1:-1, 1:-1][wide] = -1
    # Ghost XYZ may be negative near the origin. Translation is immaterial.
    visible = np.pad(~wide, 1, constant_values=True)
    offset = np.minimum(t[visible].min(axis=0) - 1, 0)
    t[visible] -= offset
    return fold_mend.direction_prior(t)[1:-1, 1:-1] + offset


def boundary_check(cut):
    cut = np.asarray(cut, dtype=float)
    m = cut[..., 0] < 0
    wide = ndimage.binary_dilation(m)
    rim = wide & ~m
    guess = predict_rim(cut, wide)
    miss = np.linalg.norm((guess - cut)[rim], axis=-1)
    curv = []
    for axis in (0, 1):
        stable = np.lib.stride_tricks.sliding_window_view(~m, 3, axis=axis).all(-1)
        curv.extend(np.linalg.norm(np.diff(cut, 2, axis=axis), axis=-1)[stable])
    reach = float(ndimage.distance_transform_edt(m).max())
    dispersion = float(np.std(curv))
    score = max(float(miss.max()) / 10, reach * dispersion / 20)
    return {
        "rim_peak": float(miss.max()),
        "rim_mean": float(miss.mean()),
        "reach": reach,
        "bend_sd": dispersion,
        "score": score,
    }


def check_change(seed, base, corrected, m):
    """Repeat geometric safety limits after the bounded update."""

    def faces(a):
        p, q, r, s = a[:-1, :-1], a[1:, :-1], a[:-1, 1:], a[1:, 1:]
        return np.stack([np.cross(q - p, r - p), np.cross(r - s, q - s)])

    i, j = lattice_edges(m)
    x = corrected.reshape(-1, 3)
    lengths = np.linalg.norm(x[i] - x[j], axis=1)
    tri = faces(corrected)
    issues = []
    if (
        lengths.min() < 9
        or lengths.max() > 33
        or np.linalg.norm(tri, axis=-1).min() < 80
    ):
        issues.append("irregular grid")
    elif np.min((unit(tri) * unit(faces(seed))).sum(-1)) < 0.72:
        issues.append("large rotation")
    if (
        np.linalg.norm((corrected - base)[m], axis=-1).max() > 4
        or np.linalg.norm((corrected - seed)[m], axis=-1).max() > 14
    ):
        issues.append("unstable displacement")
    return issues


def solve(cut, ct, lo):
    """Take only the broken crop and local CT. Do not relax v2 refusals."""
    v2, diag, aux = fold_mend.solve(cut, ct, lo)
    v1 = aux["v1"]
    mask = cut[..., 0] < 0
    risk = boundary_check(cut)
    v = v2.astype(float)
    data, _ = slab(v, mask, ct, lo)
    eq = constraints(data, window=6, band=3)
    support = sum(w.reshape(data.shape[:2]) for _, w in eq) * 0.5
    inner = mask[1:-1, 1:-1]
    region = (
        ndimage.zoom(inner.astype("f"), np.array(support.shape) / inner.shape, order=1)
        > 0.5
    )
    confidence = float(support[region].mean())
    alpha = (
        0.0
        if aux["v1_info"]["reject"]
        else float(np.clip((confidence - 0.60) / 0.15, 0, 1))
    )
    n = normals(v)[mask]
    displacement = np.clip(alpha * np.sum((v1 - v)[mask] * n, axis=-1), -3.99, 3.99)
    result = v2.copy()
    result[mask] = (v[mask] + displacement[:, None] * n).astype("f")
    if (
        not np.isfinite(result).all()
        or mend.invalid(result).any()
        or not np.isfinite([confidence, *risk.values()]).all()
    ):
        raise ValueError("Invalid correction")
    rejects = list(diag["reject"])
    if risk["rim_peak"] >= 10:
        rejects.append("visible rim prediction error")
    if risk["reach"] * risk["bend_sd"] >= 20:
        rejects.append("variable curvature over unsupported span")
    if alpha:
        rejects.extend(
            check_change(aux["seed"].astype(float), v, result.astype(float), mask)
        )
    risk.update(
        reject=list(dict.fromkeys(rejects)),
        depth_support=confidence,
        normal_weight=alpha,
        update=float(np.max(abs(displacement))),
    )
    return (
        result,
        risk,
        {"v1": v1, "guided": v2, "v1_info": aux["v1_info"], "v2_info": diag},
    )


def repair(folder, volume, dest, at):
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    if any(dest.resolve().is_relative_to(p.resolve()) for p in (folder, volume)):
        raise ValueError("Use a fresh directory outside both inputs")
    grid, meta = mend.read_mesh(folder)
    crop, hidden = mend.select(grid, at)
    cut = grid[crop].copy()
    cut[hidden] = -1
    pre = preflight(cut)
    if pre["reason"]:
        raise ValueError(pre["reason"])
    lo, hi = mend.bounds(cut)
    ct = mend.read_ct(volume, lo, hi)
    candidate, risk, aux = solve(cut, ct, lo)
    info = {
        "method": "CT Mend v3",
        "at": list(at),
        "risk": risk,
        "status": "Refused, no export."
        if risk["reject"]
        else "Inspect against CT before adopting. Sheet identity unverified.",
        "v2": aux["v2_info"],
        "v1": aux["v1_info"],
        "input_hashes": {
            f: mend.checksum(folder / f)
            for f in ("x.tif", "y.tif", "z.tif", "meta.json")
        },
        "ct_sha256": hashlib.sha256(ct.tobytes()).hexdigest(),
        "voxel_bounds_zyx": [lo.tolist(), hi.tolist()],
    }
    if not risk["reject"]:
        out = grid.copy()
        out[crop][hidden] = candidate[hidden]
        mend.export(dest, out, meta["scale"], info)
    return info


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("mesh", "volume", "output"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--at", nargs=2, type=int, required=True, metavar=("ROW", "COL"))
    args = cli.parse_args()
    report = repair(args.mesh, args.volume, args.output, args.at)
    print(json.dumps(report, indent=2, allow_nan=False))
    if report["risk"]["reject"]:
        raise SystemExit(2)
