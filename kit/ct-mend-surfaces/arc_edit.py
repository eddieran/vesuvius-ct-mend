"""Optional four-ring adjustment of explicitly selected CT Mend 2.1 L0 repairs."""

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

# For python -I, find the extension first. spring_review then selects the original kit.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import spring_review
from arc_adjust import adjust

gm = spring_review.gm


def _window(grid, at):
    crop, hole = gm.mend.select(grid, at)
    if any(s.start < 2 or s.stop + 2 > n for s, n in zip(crop, grid.shape[:2])):
        return None
    sl = tuple(slice(s.start - 2, s.stop + 2) for s in crop)
    mask = np.pad(hole, 2)
    if not np.array_equal(gm.mend.invalid(grid[sl]), mask):
        return None
    return sl, mask


def _selection(src, review):
    report = spring_review.review(src, review)
    grid, meta = gm.read_grid(src)
    if not np.all(np.asarray(meta["scale"], dtype="f") == np.float32(0.05)):
        raise ValueError(
            "This extension requires a .05 grid in original L0 coordinates"
        )
    windows = {}
    for row in report["rows"]:
        if row["accepted"] and row["status"] == "no_alert":
            window = _window(grid, row["at"])
            if window is not None:
                windows[row["id"]] = window
    return windows, report["review_manifest_sha256"], grid, meta


def eligible(src: Path, review: Path) -> list[int]:
    """List unflagged 2.1 passes with four intact rings. Does not read CT."""
    return sorted(_selection(src, review)[0])


def _update(grid, output, window, size, i):
    sl, mask = window
    # Every correction sees the same, unmodified source. Never feed back another fill.
    old = output[sl][mask].copy()
    candidate, info, _ = adjust(grid[sl].copy(), old.astype(float), True)
    if not info["accepted"] or info["alert"] is not False:
        raise ValueError(f"Decision or elastic warning changed at {i}")
    if not info["fallback"] and (
        (candidate < 0).any() or (candidate > size[::-1] - 1).any()
    ):
        info["fallback"].append("volume extent")
    if info["fallback"]:
        points = old
    else:
        if (
            candidate.shape != old.shape
            or gm.mend.invalid(candidate).any()
            or np.linalg.norm(candidate - old, axis=1).max() > 4
        ):
            raise ValueError(f"Invalid adjustment at {i}")
        points = candidate.astype("<f4")
        if np.linalg.norm(points.astype(float) - old, axis=1).max() > 4:
            info["fallback"].append("float32 displacement")
            points = old
    output[sl][mask] = points
    return dict(
        id=i,
        nodes=len(old),
        **info,
        changed_nodes=int((points != old).any(axis=1).sum()),
        max_move=float(np.linalg.norm(points.astype(float) - old, axis=1).max()),
    )


def compose(src: Path, volume: Path, review: Path, dest: Path, ids: list[int]) -> dict:
    """Reproduce selected baseline proposals and publish a new review candidate."""
    gm.outside(dest, src, volume, review)
    if dest.suffix != ".tifxyz" or any(
        p.suffix in (".tifxyz", ".zarr") for p in dest.resolve().parents
    ):
        raise ValueError("Choose a fresh .tifxyz outside all meshes and volumes")
    if (
        not ids
        or any(type(i) is not int or i < 1 for i in ids)
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("Choose distinct positive integer IDs explicitly")
    ids = sorted(ids)
    windows, seal, grid, meta = _selection(src, review)
    if dest.name == meta["uuid"]:
        raise ValueError("Choose a UUID distinct from the source mesh")
    if not set(ids) <= windows.keys():
        raise ValueError("Select only unflagged 2.1 passes with four intact rings")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".arc-") as tmp:
        baseline = gm.compose(src, volume, review, Path(tmp) / "baseline", ids)
        output, _ = gm.read_grid(baseline)
        details = json.loads((baseline / "repair.json").read_bytes())
        size = gm.inspect(src, volume)[3]
        rows = []
        fixed = np.ones(grid.shape[:2], bool)
        for i in ids:
            sl, mask = windows[i]
            fixed[sl][mask] = False
            rows.append(_update(grid, output, windows[i], size, i))
        if (
            output[fixed].tobytes() != grid[fixed].tobytes()
            or gm.mend.invalid(output[~fixed]).any()
            or int((~fixed).sum()) != details["nodes"]
            or gm.identity(src, volume) != details["input"]
            or gm.mend.checksum(review / "manifest.sha256") != seal
            or gm.verify(review)["input"] != details["input"]
            or any(
                gm.mend.checksum(volume / "0" / k) != h
                for k, h in details["tile_sha256"].items()
            )
        ):
            raise ValueError("Changed input, review, CT or fixed coordinates")
        details.update(
            method="CT Mend 2.1 with optional Arc adjustment (L0 .05)",
            ids=ids,
            review_manifest_sha256=seal,
            rows=rows,
            adjusted_ids=[r["id"] for r in rows if not r["fallback"]],
            fallback_ids=[r["id"] for r in rows if r["fallback"]],
            changed_nodes=sum(r["changed_nodes"] for r in rows),
        )
        gm.export_grid(dest, output, meta["scale"], details)
    return details


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    listing = sub.add_parser("eligible")
    edit = sub.add_parser("compose")
    for cmd in (listing, edit):
        cmd.add_argument("src", type=Path)
        if cmd is edit:
            cmd.add_argument("volume", type=Path)
        cmd.add_argument("review", type=Path)
    edit.add_argument("dest", type=Path)
    edit.add_argument("--take", nargs="+", type=int, required=True)
    args = cli.parse_args()
    result = (
        eligible(args.src, args.review)
        if args.action == "eligible"
        else compose(args.src, args.volume, args.review, args.dest, args.take)
    )
    print(json.dumps(result, indent=2, allow_nan=False))
