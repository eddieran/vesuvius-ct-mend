"""Optional second opinion for selected CT Mend gaps, preserving the elastic gate.

For a release, place this file at evidence/risk/prize_risk.py with kit/ at the
repository root. Review uses the original mesh and the sealed plan. Export
calls the existing checked exporter only after all selected sites pass.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def _across(xyz, gap, linked):
    """Cubic Hermite interpolation using one-sided slopes outside each gap."""
    ans = np.zeros_like(xyz, dtype=float)
    for y, missing in enumerate(gap):
        edges = np.flatnonzero(np.diff(np.r_[False, missing, False]))
        runs = edges.reshape(-1, 2)
        i = 0
        while i < len(runs):
            start, stop = runs[i]
            i += 1
            while linked and i < len(runs) and runs[i, 0] == stop + 1:
                stop = runs[i, 1]
                i += 1
            a, b = start - 1, stop
            if a < 1 or b + 1 >= len(missing) or missing[a-1] or missing[b+1]:
                return None
            p, q = xyz[y, a], xyz[y, b]
            left = (p - xyz[y, a-1]) * (b-a)
            right = (xyz[y, b+1] - q) * (b-a)
            if not missing[start:stop].all():
                from scipy.interpolate import CubicSpline

                observed = np.flatnonzero(~missing[a:b+1]) + a
                slopes = ((1, p-xyz[y, a-1]), (1, xyz[y, b+1]-q))
                curve = CubicSpline(observed, xyz[y, observed], bc_type=slopes)
                targets = np.flatnonzero(missing[start:stop]) + start
                ans[y, targets] = curve(targets)
                continue
            t = (np.arange(1, b-a, dtype=float) / (b-a))[:, None]
            ans[y, start:stop] = (
                p + t*t*(3 - 2*t)*(q-p)
                + t*(1-t)*((1-t)*left - t*right)
            )
    return ans


def directional(cut, proposal, *, linked=True):
    """A proposal and two rim-only opinions, in solver units, u and v equally weighted."""
    grid = np.asarray(cut, dtype=float)
    pts = np.asarray(proposal, dtype=float)
    if grid.ndim != 3 or grid.shape[2] != 3 or not np.isfinite(grid).all():
        raise ValueError("Expected a finite 3D chart")
    m = (grid == -1).all(-1)
    if (not m.any() or min(m.shape) < 5 or max(m.shape) > 39 or m.sum() > 1024
            or pts.shape != (int(m.sum()), 3) or not np.isfinite(pts).all()
            or (pts < 0).any() or (pts == 0).all(-1).any()
            or (grid[~m] < 0).any() or (grid[~m] == 0).all(-1).any()):
        raise ValueError("Invalid mask, rim or proposal")
    row = _across(grid, m, linked)
    col = _across(grid.swapaxes(0, 1), m.T, linked)
    if row is None or col is None:
        return {"hold": True, "peak": None, "reason": "missing outer anchor"}, None
    u, v = row[m], col.swapaxes(0, 1)[m]
    d = np.stack([np.linalg.norm(a-b, axis=1)
                  for a, b in ((u, v), (u, pts), (v, pts))])
    if not np.isfinite(d).all():
        raise ValueError("Nonfinite disagreement")
    pair, node = np.unravel_index(np.argmax(d), d.shape)
    peak = float(d[pair, node])
    detail = {"hold": peak > 20, "peak": peak, "pair": ("row/column", "row/CT", "column/CT")[pair],
              "local_yx": np.argwhere(m)[node].tolist()}
    return detail, (u, v)


def review(mesh, folder, seal=None):
    """Repeat the complete original spring check and bind each new check to its inputs."""
    import checked_export as old

    sr = old.spring_review
    gm = sr.gm
    mesh, folder = Path(mesh), Path(folder)
    report = sr.review(mesh, folder, review_sha256=seal)
    stamp = report["review_manifest_sha256"]
    raw = gm.verify(folder)
    grid, _ = gm.read_grid(mesh)
    rows = []
    for r, original in zip(report["rows"], raw["rows"], strict=True):
        detail = None
        if r["accepted"]:
            sl, mask = gm.mend.select(grid, r["at"])
            points = np.load(folder / f"proposal-{r['id']:03}.npy", allow_pickle=False)
            if (original["id"] != r["id"] or points.dtype != np.dtype("<f4")
                    or gm.digest(points.tobytes()) != original["proposal_sha256"]):
                raise ValueError("Changed proposal")
            patch = grid[sl].copy()
            patch[mask] = -1
            detail, _ = directional(patch, points)
            if "local_yx" in detail:
                detail["mesh_yx"] = [s.start+i for s, i in zip(sl, detail["local_yx"])]
        rows.append({"id": r["id"], "at": r["at"], "original": r["status"],
                     "directional": detail, "selectable": bool(
                         r["status"] == "no_alert" and detail and not detail["hold"])})
    if (gm.verify(folder) != raw or sr._source(mesh) != raw["input"]["source"]
            or gm.mend.checksum(folder / "manifest.sha256") != stamp):
        raise ValueError("Inputs changed during review")
    return {"review_manifest_sha256": stamp, "rows": rows,
            "notice": "Inspect against CT in neighbouring sections. Agreement cannot establish layer identity."}


def eligible(rows, ids):
    if (not ids or not all(type(i) is int and 1 <= i <= len(rows) for i in ids)
            or len(ids) != len(set(ids))):
        raise ValueError("Select distinct local IDs")
    refused = [i for i in ids if rows[i-1]["id"] != i or not rows[i-1]["selectable"]]
    if refused:
        raise ValueError(f"Selection contains held or refused IDs {refused}")


def main():
    root = Path(__file__).resolve().parent
    kit = root / "entry" if (root / "entry/checked_export.py").is_file() else root.parents[1] / "kit"
    if not (kit / "checked_export.py").is_file():
        raise FileNotFoundError("Missing checked exporter")
    sys.path.insert(0, str(kit))
    import checked_export as old

    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("mesh", type=Path)
    cli.add_argument("plan", type=Path)
    cli.add_argument("--review-sha256")
    cli.add_argument("--volume", type=Path)
    cli.add_argument("--dest", type=Path)
    cli.add_argument("--take", type=int, nargs="+", action="extend")
    a = cli.parse_args()
    flags = [a.volume, a.dest, a.take]
    if any(flags) and not all(flags):
        cli.error("Supply --volume, --dest and --take together for export")
    try:
        data = review(a.mesh, a.plan, a.review_sha256)
        if a.take:
            eligible(data["rows"], a.take)
            data["export"] = old.export(a.mesh, a.volume, a.plan, a.dest, a.take,
                                        data["review_manifest_sha256"])
        print(json.dumps(data, indent=2, allow_nan=False))
    except (ValueError, OSError, KeyError, TypeError, RuntimeError, IndexError) as e:
        cli.error(str(e))


if __name__ == "__main__":
    main()
