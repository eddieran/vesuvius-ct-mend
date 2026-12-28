"""CT Mend 2.1. Keep the v2 geometry. Withhold export when the visible rim is unreliable."""

import argparse
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

import fold_mend
import mend
from natural_sites import discover
from repair_bench import manifest, write
from risk_mend import boundary_check, preflight
from sources import ROOT


def solve(cut, ct, lo):
    result, details, aux = fold_mend.solve(cut, ct, lo)
    check = boundary_check(cut)
    if not np.isfinite(list(check.values())).all():
        raise ValueError("Invalid risk estimate")
    reasons = list(details["reject"])
    if check["rim_peak"] >= 10:
        reasons.append("visible rim prediction error")
    if check["reach"] * check["bend_sd"] >= 20:
        reasons.append("variable curvature over unsupported span")
    check["reject"] = reasons
    return result, {"v2": details, "risk": check, "accepted": not reasons}, aux


def process(grid, scale, volume, at, dest, images=False):
    sl, m = mend.select(grid, at)
    cut = grid[sl].copy()
    cut[m] = -1
    status = preflight(cut)
    row = {
        "at": list(at),
        "nodes": int(m.sum()),
        "pitch": status["pitch"],
        "accepted": False,
        "mesh": None,
    }
    if status["reason"]:
        return {**row, "unsupported": status["reason"]}
    lo, hi = mend.bounds(cut)
    ct = mend.read_ct(volume, lo, hi)
    pred, details, _ = solve(cut, ct, lo)
    row.update(details)
    row["voxel_bounds_zyx"] = [lo.tolist(), hi.tolist()]
    if row["accepted"]:
        restored = grid.copy()
        restored[sl][m] = pred[m]
        row["mesh"] = dest.name
        mend.export(
            dest,
            restored,
            scale,
            {
                "method": "CT Mend 2.1",
                "status": "Confirm sheet identity against CT before adopting.",
                **row,
            },
        )
        actual, _ = mend.read_mesh(dest)
        if not np.array_equal(actual, restored, equal_nan=True):
            raise ValueError("Output readback failed")
    if images:
        from multi_review import write_plate

        plate = dest.with_suffix(".png")
        write_plate(plate, ct, lo, cut, pred, m, at, row["accepted"])
        row["image"] = plate.name
    return row


def run(src, volume, batch, at=None, minimum=4):
    if batch.exists() or batch.is_symlink():
        raise FileExistsError(batch)
    if any(batch.resolve().is_relative_to(p.resolve()) for p in (src, volume)):
        raise ValueError("Write outside the source directories")
    grid, meta = mend.read_mesh(src)
    if at is None:
        positions = [r["at"] for r in discover(grid, minimum)["sites"]]
    else:
        mend.select(grid, at)
        positions = [at]
    reports = batch / "reports"
    reports.mkdir(parents=True)
    write(
        reports / "plan.json",
        {
            "positions": positions,
            "hashes": {
                key: mend.checksum(src / key)
                for key in ("x.tif", "y.tif", "z.tif", "meta.json")
            },
        },
    )
    results = []
    for i, rc in enumerate(positions, 1):
        row = process(grid, meta["scale"], volume, rc, batch / f"gap-{i:02}.tifxyz")
        results.append(row)
        write(reports / f"gap-{i:02}.json", row)
        reason = row.get("unsupported") or ", ".join(row["risk"]["reject"])
        print(i, rc, row["mesh"] or "REFUSED", reason, flush=True)
    write(
        reports / "metrics.json",
        {
            "method": "CT Mend 2.1",
            "status": "Independent proposals only. Inspect every gap in CT.",
            "results": results,
        },
    )
    (batch / "manifest.sha256").write_text(manifest(batch))
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mesh", type=Path)
    cli.add_argument("volume", type=Path)
    cli.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs" / datetime.now(UTC).strftime("mend-%Y%m%dT%H%M%S%fZ"),
    )
    scope = cli.add_mutually_exclusive_group(required=True)
    scope.add_argument("--at", type=int, nargs=2, metavar=("ROW", "COL"))
    scope.add_argument(
        "--all", action="store_true", help="Test each eligible component separately"
    )
    cli.add_argument("--minimum", type=int, default=4, help="Only used with --all")
    args = cli.parse_args()
    rows = run(args.mesh, args.volume, args.output, args.at, args.minimum)
    print(sum(r["accepted"] for r in rows), "of", len(rows), "exported to", args.output)
    if not any(r["accepted"] for r in rows):
        raise SystemExit(2)
