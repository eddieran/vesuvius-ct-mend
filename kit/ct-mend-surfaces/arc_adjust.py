"""Bounded CT and visible-fold refinement. All units here are 1/20 grid edge."""

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import minimize

from fold_mend import direction_prior
from ridge_transport import transport
from risk_mend import check_change
from sheet_repair import bending, normals
from spring_review import assess


def areas(grid, mask):
    """Separate triangles incident on the repair from unchanged support."""
    p, q, r, s = grid[:-1, :-1], grid[1:, :-1], grid[:-1, 1:], grid[1:, 1:]
    a, b, c, d = mask[:-1, :-1], mask[1:, :-1], mask[:-1, 1:], mask[1:, 1:]
    area = np.linalg.norm(
        np.stack([np.cross(q - p, r - p), np.cross(r - s, q - s)]), axis=-1
    )
    hit = np.stack([a | b | c, b | c | d])
    return {
        "min_touched": float(area[hit].min()),
        "min_old": float(area[~hit].min()),
        "bad_touched": int((area[hit] < 80).sum()),
        "bad_old": int((area[~hit] < 80).sum()),
    }


def energy(grid, mask):
    """Quadratic bending plus local edge-length springs and normal anchoring."""
    reference = grid.reshape(-1, 3).astype(float)
    xyz = reference.copy()
    axis = normals(grid.astype(float))[mask]
    ids = np.arange(mask.size).reshape(mask.shape)
    m = mask.ravel()
    terms = []
    for weight, a, b in (
        (5.0, ids[:, :-1], ids[:, 1:]),
        (5.0, ids[:-1], ids[1:]),
        (1.25, ids[:-1, :-1], ids[1:, 1:]),
        (1.25, ids[:-1, 1:], ids[1:, :-1]),
    ):
        marked = m[a] | m[b]
        lengths = np.linalg.norm(reference[a] - reference[b], axis=-1)
        known = (~marked).astype(float)
        denominator = gaussian_filter(known, 2.0)
        target = gaussian_filter(lengths * known, 2.0) / np.maximum(1e-12, denominator)
        target[denominator < 1e-8] = np.median(lengths[~marked])
        terms.append(
            (a[marked], b[marked], np.full(marked.sum(), weight), target[marked])
        )
    a, b, k, rest = map(np.concatenate, zip(*terms, strict=True))
    op = bending(mask.shape)
    hessian = (op.T @ op).tocsr()[m]

    def fg(x):
        d = x.reshape(-1, 3)
        dot = np.sum(d * axis, axis=1, keepdims=True)
        xyz[m] = reference[m] + d
        edges = xyz[a] - xyz[b]
        length = np.maximum(1e-8, np.linalg.norm(edges, axis=-1))
        res = length - rest
        imp = edges * (k * res / length)[:, None]
        grad = np.zeros_like(xyz)
        np.add.at(grad, a, imp)
        np.add.at(grad, b, -imp)
        cost = 0.5 * (
            np.sum(d * d)
            + 7 * np.sum(dot * dot)
            + np.dot(k * res, res)
            + 0.8 * np.sum((op @ xyz) ** 2)
        )
        return cost, (d + 7 * dot * axis + grad[m] + 0.8 * (hessian @ xyz)).ravel()

    return fg


def refine(grid, mask):
    fit = minimize(
        energy(grid, mask),
        np.zeros(3 * int(mask.sum())),
        method="L-BFGS-B",
        jac=True,
        options={"ftol": 1e-10, "gtol": 1e-6, "maxiter": 150},
    )
    if not fit.success or not np.isfinite(fit.x).all():
        return None
    result = grid.copy()
    result[mask] += fit.x.reshape(-1, 3)
    return result


def adjust(big, baseline, accepted):
    """Use the same accepted holes; any unsafe correction reverts to baseline."""
    g = big.astype(float)
    m = (big == -1).all(-1)
    if (
        not m.any()
        or not np.isfinite(g).all()
        or (g[~m] < 0).any()
        or not np.isfinite(baseline).all()
        or (baseline < 0).any()
        or baseline.shape != (m.sum(), 3)
    ):
        raise ValueError("Invalid proposal")
    g[m] = baseline
    core = np.s_[2:-2, 2:-2]
    mask = m[core]
    source = g[core]
    alert = bool(assess(source.astype("f"), mask)["warn"]) if accepted else None
    meta = {
        "accepted": bool(accepted),
        "alert": alert,
        "fallback": [],
        "before": areas(source, mask),
    }
    ridge = transport(big)
    start = g.copy()
    start[m] = 0.8 * baseline + 0.2 * ridge[m]
    trial = refine(start, m)
    if trial is None or (trial[m] < 0).any():
        meta["fallback"].append("invalid fit")
    else:
        seed = direction_prior(big[core])
        meta["step"] = float(np.linalg.norm(trial[m] - baseline, axis=1).max())
        meta["after"] = areas(trial[core], mask)
        meta["fallback"] += check_change(seed, source, trial[core], mask)
        if (
            not meta["fallback"]
            and accepted
            and not alert
            and assess(trial[core].astype("f"), mask)["warn"]
        ):
            meta["fallback"].append("new elastic warning")
    new = baseline.copy() if meta["fallback"] else trial[m].copy()
    return (
        new,
        meta,
        {"ridge": ridge[m], "blend": start[m], "metric": refine(g, m), "trial": trial},
    )
