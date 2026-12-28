"""Offline, selection-based CT Mend. Geometry-only TIFXYZ and registered Zarr L0."""

import argparse
import hashlib
import json
import re
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy import ndimage

import ct_mend
import mend
import sheet_repair
import sparse_ct
from registered_grid import export_grid, read_grid
from tile_support import TileSupport, _header

VERSION = "CT Mend 2.1 / selected patches v1"
NOTICE = (
    "Review this candidate against the original scan. Sheet identity is unverified."
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def save(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write("\n")


def identity(src, volume):
    names = ["x.tif", "y.tif", "z.tif", "meta.json"]
    if (src / "repair.sha256").exists():
        names.extend(["repair.sha256", "repair.json"])
    return {
        "method": VERSION,
        "source": {k: mend.checksum(src / k) for k in names},
        "volume": volume.name,
        "headers": {k: mend.checksum(volume / k) for k in (".zattrs", "0/.zarray")},
    }


def inspect(src, volume):
    target = re.search(r"-on-(\d{14})-", src.name)
    scan = re.match(r"(\d{14})-", volume.name)
    if target and scan and target[1] != scan[1]:
        raise ValueError("Mesh targets a different volume")
    stamp = identity(src, volume)
    grid, meta = read_grid(src)
    size, step, sep = _header(volume)
    if np.any(grid >= size[::-1]):
        raise ValueError("Coordinates outside volume")
    if identity(src, volume) != stamp:
        raise ValueError("Changed input")
    return grid, meta, stamp, size, step, sep


def locate(grid, minimum=4):
    if minimum < 1:
        raise ValueError("Minimum must be positive")
    labels, n = ndimage.label(mend.invalid(grid), np.ones((3, 3)))
    counts = np.bincount(labels.ravel(), minlength=n + 1)
    points = []
    for i, box in enumerate(ndimage.find_objects(labels), 1):
        if counts[i] < minimum or any(
            sl.start < 2 or sl.stop + 2 > s
            for sl, s in zip(box, labels.shape, strict=True)
        ):
            continue
        at = [
            int(a.start + b)
            for a, b in zip(box, np.argwhere(labels[box] == i)[0], strict=True)
        ]
        try:
            mend.select(grid, at)
        except ValueError:
            continue
        points.append(at)
    return points


@contextmanager
def sampling():
    # Only the solver module is rebound. Use a dedicated CLI process.
    with patch.object(sheet_repair, "ndimage", sparse_ct.LocalSampling()):
        yield


def try_site(grid, volume, at, size, factory=TileSupport):
    sl, mask = mend.select(grid, at)
    cut = grid[sl].copy()
    pre = ct_mend.preflight(cut)
    lo, hi = mend.bounds(cut)
    info = {
        "at": list(at),
        "nodes": int(mask.sum()),
        "pitch": pre["pitch"],
        "bounds": [lo.tolist(), hi.tolist()],
        "accepted": False,
        "needed": [],
        "missing": [],
        "count": 0,
    }
    if pre["reason"] or np.any(hi > size):
        return {**info, "unsupported": pre["reason"] or "outside registered CT"}, None
    ct = factory(volume, lo, hi)
    candidate = None
    try:
        result, diagnostics, _ = ct_mend.solve(cut, ct, lo)
    except sparse_ct.MissingSamples:
        info["unsupported"] = "missing sampled CT"
    except ValueError as e:
        if str(e) != "Insufficient CT around curved seed":
            raise
        info["unsupported"] = str(e)
    else:
        if (
            not ct.count
            or mend.invalid(result).any()
            or (result >= size[::-1]).any()
            or result[~mask].tobytes() != cut[~mask].tobytes()
        ):
            raise ValueError("Invalid patch or changed fixed points")
        candidate = np.ascontiguousarray(result[mask], dtype="<f4")
        info.update(diagnostics, proposal_sha256=digest(candidate.tobytes()))
    info.update(needed=sorted(ct.needed), missing=sorted(ct.missing), count=ct.count)
    return info, candidate


def outside(out, *inputs):
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    if any(out.resolve().is_relative_to(p.resolve()) for p in inputs):
        raise ValueError("Choose a destination outside the inputs")


def plan(src, volume, out, positions=None, minimum=4):
    outside(out, src, volume)
    grid, meta, stamp, size, step, sep = inspect(src, volume)
    if positions is None:
        positions = locate(grid, minimum)
    seen = set()
    for at in positions:
        sl, mask = mend.select(grid, at)
        key = tuple(s.start for s in sl) + tuple(np.argwhere(mask)[0])
        if key in seen:
            raise ValueError("Duplicate component")
        seen.add(key)
    out.mkdir(parents=True)
    save(
        out / "plan.json",
        {"input": stamp, "positions": positions, "scale": meta["scale"]},
    )
    rows = []
    with sampling():
        for i, at in enumerate(positions, 1):
            row, coords = try_site(grid, volume, at, size)
            row["id"] = i
            rows.append(row)
            if coords is not None:
                np.save(out / f"proposal-{i:03}.npy", coords, allow_pickle=False)
            save(out / f"gap-{i:03}.json", row)
    keys = sorted({k for r in rows for k in r["needed"]})
    absent = sorted({k for r in rows for k in r["missing"]})
    assets = {k: mend.checksum(volume / "0" / k) for k in keys if k not in absent}
    if stamp != identity(src, volume):
        raise ValueError("Changed input")
    result = {
        "input": stamp,
        "notice": NOTICE,
        "rows": rows,
        "missing": absent,
        "tile_sha256": assets,
        "chunk_bytes": int(step.prod()),
        "separator": sep,
    }
    save(out / "review.json", result)
    (out / "manifest.sha256").write_text(
        "".join(
            f"{mend.checksum(p)}  {p.name}\n"
            for p in sorted(out.iterdir())
            if p.name != ".DS_Store"
        )
    )
    return result


def verify(folder):
    actual = "".join(
        f"{mend.checksum(p)}  {p.name}\n"
        for p in sorted(folder.iterdir())
        if p.name not in ("manifest.sha256", ".DS_Store")
    )
    if actual != (folder / "manifest.sha256").read_text():
        raise ValueError("Changed review")
    return json.loads((folder / "review.json").read_text())


def compose(src, volume, review, dest, ids):
    """Re-solve only selected sites from the original input without feeding results back."""
    outside(dest, src, volume, review)
    records = verify(review)
    grid, meta, stamp, size, _, _ = inspect(src, volume)
    if stamp != records["input"]:
        raise ValueError("Source or CT changed")
    if (
        not ids
        or len(set(ids)) != len(ids)
        or min(ids) < 1
        or max(ids) > len(records["rows"])
    ):
        raise ValueError("Select distinct positive IDs from the review")
    output = grid.copy()
    fixed = np.ones(grid.shape[:2], bool)
    used = set()
    selected = []
    with sampling():
        for i in sorted(ids):
            original = records["rows"][i - 1]
            if not original["accepted"]:
                raise ValueError(f"Site {i} was refused")
            row, coords = try_site(grid, volume, original["at"], size)
            if {**row, "id": i} != original or coords is None:
                raise ValueError("Proposal or diagnostics changed")
            sl, mask = mend.select(grid, row["at"])
            if not fixed[sl].all():
                raise ValueError("Overlapping repairs")
            output[sl][mask] = coords
            fixed[sl][mask] = False
            used.update(row["needed"])
            selected.append(original)
    hashes = {k: mend.checksum(volume / "0" / k) for k in sorted(used)}
    if (
        any(records["tile_sha256"].get(k) != v for k, v in hashes.items())
        or stamp != identity(src, volume)
        or verify(review) != records
        or output[fixed].tobytes() != grid[fixed].tobytes()
        or mend.invalid(output[~fixed]).any()
    ):
        raise ValueError("Changed CT, input or fixed coordinates")
    details = {
        "notice": NOTICE,
        "input": stamp,
        "selected": selected,
        "nodes": int((~fixed).sum()),
        "tile_sha256": hashes,
    }
    uid = digest(json.dumps(details, sort_keys=True, allow_nan=False).encode())[:24]
    dest.mkdir(parents=True)
    target = dest / ("mend-" + uid + ".tifxyz")
    export_grid(target, output, meta["scale"], details)
    return target


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    preview = sub.add_parser(
        "plan", help="Inspect eligible gaps and list needed and missing chunks"
    )
    combine = sub.add_parser(
        "compose", help="Recheck an explicit subset and export a new candidate grid"
    )
    for cmd in (preview, combine):
        cmd.add_argument("mesh", type=Path)
        cmd.add_argument("volume", type=Path)
        cmd.add_argument("review", type=Path)
    preview.add_argument(
        "--at", action="append", type=int, nargs=2, metavar=("ROW", "COL")
    )
    preview.add_argument("--minimum", type=int, default=4)
    combine.add_argument("destination", type=Path)
    combine.add_argument("--take", nargs="+", type=int, required=True)
    args = cli.parse_args()
    if args.action == "plan":
        record = plan(args.mesh, args.volume, args.review, args.at, args.minimum)
        for r in record["rows"]:
            reason = (
                r.get("unsupported") or ", ".join(r["risk"]["reject"]) or "candidate"
            )
            print(r["id"], r["at"], r["nodes"], reason)
        print(
            "Missing tile count",
            len(record["missing"]),
            "See review.json. No mesh written.",
        )
    else:
        print(compose(args.mesh, args.volume, args.review, args.destination, args.take))
