"""Export selected plan-local IDs only after complete elastic and CT Mend checks."""

import argparse
import json
import math
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
KIT = HERE / "ct-mend-surfaces"
if HERE.name == "entry" and not KIT.exists():  # Source tree
    KIT = HERE.parent
sys.path.insert(0, str(KIT))
import spring_review

gm = spring_review.gm


def _selected(report, ids):
    rows = report["rows"]
    if any(i < 1 or i > len(rows) for i in ids):
        raise ValueError("Unknown local ID. Use the numbers from this review plan.")
    peaks = {}
    for i in ids:
        row = rows[i - 1]
        if type(row["id"]) is not int or row["id"] != i or not row["accepted"]:
            raise ValueError(f"Local ID {i} was refused or unsupported by CT Mend 2.1")
        fit = row["elastic"] or {}
        peak = fit.get("peak")
        if (
            row["status"] != "no_alert"
            or row["reasons"]
            or i in report["warn_ids"]
            or fit.get("warn") is not False
            or fit.get("converged") is not True
            or type(peak) not in (float, int)
            or not math.isfinite(peak)
            or not 0 <= peak <= 10
        ):
            raise ValueError(f"Local ID {i} failed the full elastic check")
        peaks[str(i)] = peak
    return peaks


def export(mesh, volume, review, dest, ids, review_sha256=None):
    """Publish a fresh directory with one unmodified 2.1 candidate or fail as a unit."""
    mesh, volume, review, dest = map(Path, (mesh, volume, review, dest))
    gm.outside(dest, mesh, volume, review)
    ids = list(ids)
    if not ids or any(type(i) is not int for i in ids) or len(set(ids)) != len(ids):
        raise ValueError("Select distinct positive local IDs from this review")
    ids.sort()
    report = spring_review.review(mesh, review, review_sha256=review_sha256)
    peaks = _selected(report, ids)
    seal = report["review_manifest_sha256"]

    def unchanged():
        if gm.mend.checksum(review / "manifest.sha256") != seal:
            raise ValueError("Review changed after elastic checks")

    unchanged()
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".checked-", dir=dest.parent) as tmp:
        # Retain the original re-solve, fixed rim, overlap and CT byte checks.
        staged = Path(tmp) / "candidate"
        target = spring_review.legacy.export(mesh, volume, review, staged, ids)
        details = json.loads((target / "repair.json").read_bytes())
        if (
            [r["id"] for r in details["selected"]] != ids
            or gm.verify(review)["input"] != details["input"]
            or gm.identity(mesh, volume) != details["input"]
        ):
            raise ValueError("Selection or source changed during export")
        unchanged()
        result = {
            "ok": True,
            "ids": ids,
            "nodes": details["nodes"],
            "output": str(dest / target.name),
            "elastic_peak_voxels": peaks,
            "review_manifest_sha256": seal,
            "repair_manifest_sha256": gm.mend.checksum(target / "repair.sha256"),
            "notice": gm.NOTICE,
        }
        gm.outside(dest, mesh, volume, review)
        staged.rename(dest)
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("mesh", "volume", "review", "dest"):
        cli.add_argument(name, type=Path)
    cli.add_argument(
        "--take",
        dest="ids",
        action="extend",
        type=int,
        nargs="+",
        required=True,
        help="Local IDs from this review. The whole selection must pass.",
    )
    cli.add_argument(
        "--review-sha256", help="Expected SHA-256 of REVIEW/manifest.sha256"
    )
    args = cli.parse_args()
    try:
        result = export(**vars(args))
    except (OSError, ValueError, KeyError, TypeError, IndexError, RuntimeError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}), file=sys.stderr)
        return 1
    print(json.dumps(result, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
