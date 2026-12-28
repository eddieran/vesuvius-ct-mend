"""Advisory checks on an existing CT Mend 2.1 plan. No CT access or mesh export.

Place this script beside the extracted ct-mend-grid directory and run
python -I -B spring_review.py INPUT.tifxyz REVIEW_DIRECTORY
using the same environment as the original kit. JSON goes to stdout.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
KIT = HERE / "ct-mend-grid"
sys.path.insert(0, str(KIT if KIT.is_dir() else HERE))
import grid_review as legacy

gm = legacy.gm


def assess(surface, mask):
    """Reuse the original fit above 1% compression. Complete every skipped fit."""
    result = legacy.assess(surface, mask)
    result["legacy_warn"] = result["warn"]
    if result["peak"] is None:
        cut = surface.copy()
        cut[mask] = -1
        seed = legacy.fold_mend.direction_prior(cut).astype("f")
        other, ok = legacy.strain_mend.relaxed(seed, mask)
        peak = float(np.linalg.norm((other - surface)[mask], axis=1).max())
        if not np.isfinite(peak):
            raise ValueError("Nonfinite elastic comparison")
        result.update(converged=ok, peak=peak, warn=not ok or peak > 10.0)
    return result


def _source(mesh):
    names = ("x.tif", "y.tif", "z.tif", "meta.json")
    if (mesh / "repair.sha256").exists():
        names += ("repair.json", "repair.sha256")
    return {name: gm.mend.checksum(mesh / name) for name in names}


def _site(row, folder, grid, seen):
    i = row["id"]
    sl, mask = gm.mend.select(grid, row["at"])
    key = tuple(a.start for a in sl) + tuple(np.argwhere(mask)[0])
    if key in seen or mask.sum() != row["nodes"] or type(row["accepted"]) is not bool:
        raise ValueError(f"Duplicate or inconsistent site {i}")
    seen.add(key)
    out = {k: row[k] for k in ("id", "at", "nodes", "accepted")}
    out["elastic"] = None
    path = folder / f"proposal-{i:03}.npy"
    if row.get("unsupported"):
        if row["accepted"] or path.exists() or "proposal_sha256" in row:
            raise ValueError(f"Unsupported site has a proposal at {i}")
        return dict(out, status="unsupported", reasons=[row["unsupported"]])
    reasons = row["risk"]["reject"]
    if row["accepted"] != (not reasons) or row["missing"] or not row["count"]:
        raise ValueError(f"Inconsistent 2.1 decision at {i}")
    points = np.load(path, allow_pickle=False)
    if (
        points.shape != (int(mask.sum()), 3)
        or points.dtype != np.dtype("<f4")
        or gm.mend.invalid(points).any()
        or gm.digest(points.tobytes()) != row["proposal_sha256"]
    ):
        raise ValueError(f"Changed proposal at {i}")
    if reasons:
        return dict(out, status="refused_21", reasons=reasons)
    patch = grid[sl].copy()
    patch[mask] = points
    result = assess(patch, mask)
    flags = []
    if not result["converged"]:
        flags.append("elastic fit did not converge")
    if result["peak"] > 10:
        flags.append("peak disagreement above 10 voxels")
    return dict(
        out, elastic=result, status="inspect" if flags else "no_alert", reasons=flags
    )


def review(mesh, folder, review_sha256=None):
    """Validate the archived plan and masked source. Keep every refusal visible."""
    mesh, folder = Path(mesh), Path(folder)
    seal = folder / "manifest.sha256"
    key = gm.mend.checksum(seal)
    if review_sha256 is not None and key != review_sha256:
        raise ValueError("Unexpected review manifest SHA-256")
    report = gm.verify(folder)
    grid, meta = gm.read_grid(mesh)
    stamp = report["input"]
    if stamp["method"] != gm.VERSION or stamp["source"] != _source(mesh):
        raise ValueError("Wrong method or changed source mesh")
    plan = json.loads((folder / "plan.json").read_text())
    if (
        plan["input"] != stamp
        or plan["scale"] != meta["scale"]
        or plan["positions"] != [r["at"] for r in report["rows"]]
    ):
        raise ValueError("Changed input plan")
    rows, seen = [], set()
    for i, row in enumerate(report["rows"], 1):
        saved = json.loads((folder / f"gap-{i:03}.json").read_text())
        if row["id"] != i or saved != row:
            raise ValueError(f"Changed decision or ID at {i}")
        rows.append(_site(row, folder, grid, seen))
    if (
        gm.verify(folder) != report
        or gm.mend.checksum(seal) != key
        or _source(mesh) != stamp["source"]
    ):
        raise ValueError("Inputs changed during review")
    old = [r["id"] for r in rows if (r["elastic"] or {}).get("legacy_warn")]
    flagged = [r["id"] for r in rows if r["status"] == "inspect"]
    return {
        "method": stamp["method"],
        "volume": stamp["volume"],
        "review_manifest_sha256": key,
        "notice": "Advisory only. Original 2.1 decisions are unchanged. "
        "Inspect flagged sites in adjacent CT slices. No CT was read. "
        "A low disagreement does not establish sheet identity.",
        "rule": "Every 2.1 pass: flag non-convergence or peak disagreement > 10 voxels.",
        "attempted": len(rows),
        "accepted_21": sum(r["accepted"] for r in rows),
        "refused_21": sum(r["status"] == "refused_21" for r in rows),
        "unsupported": sum(r["status"] == "unsupported" for r in rows),
        "legacy_warn_ids": old,
        "warn_ids": flagged,
        "additional_ids": [i for i in flagged if i not in old],
        "rows": rows,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mesh", type=Path, help="Original mesh with gaps used for plan")
    cli.add_argument("folder", type=Path, help="Sealed grid_mend.py plan directory")
    cli.add_argument(
        "--review-sha256", help="Expected SHA-256 of REVIEW/manifest.sha256"
    )
    args = cli.parse_args()
    try:
        print(json.dumps(review(**vars(args)), indent=2, allow_nan=False))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        cli.error(str(exc))
