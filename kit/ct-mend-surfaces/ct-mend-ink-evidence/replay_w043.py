"""No learned weights or Docker. Check 12 registered PHerc. 139 w043 T2 tiles."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

import mend
from archive_render import OFFSETS, fma32, linear_frame, sample32
from curvature import SEGMENTS
from ink_centered import axis, phase
from sources import BUCKET, CACHE, CT, ROOT, digest_list, prepare, sha

DOC = ROOT / "docs/ink-bridge"
PLAN = ROOT / "docs/curvature/plan.json"
MESH = SEGMENTS["w043"].mesh.replace(".tifxyz", "-t2.tifxyz")
STACK = SEGMENTS["w043"].surface.replace(".zarr", "-t2.zarr")
LOCK = DOC / "w043-inputs.sha256"
PRED = DOC / "w043-predictions.sha256"


def prepare_part(later, online):
    with TemporaryDirectory() as d:
        subset = Path(d) / "inputs.sha256"
        records = []
        items = []
        for line in LOCK.read_text().splitlines():
            _, k = line.split("  ")
            if not k.startswith((CT + "/", MESH + "/", STACK + "/")) or ".." in k:
                raise ValueError("Unexpected asset")
            reference = k.startswith(STACK + "/0/0/")
            if reference == later:
                records.append(line)
                items.append((k, BUCKET + k, 28 * 128**2 if later else 128**3))
        if len(items) != (12 if later else 104):
            raise ValueError("Missing inputs")
        subset.write_text("\n".join(records) + "\n")
        prepare(items, subset, online)


def half(start, scale):
    step = np.float32(scale)
    origin = np.float32(np.float32(start + 0.5) * step - 4 * float(step))
    return fma32(np.arange(4, 132, dtype=np.float32), step, origin)


def render_tile(grid, canvas, scales, start, ct_root, centered=True):
    """One 128-square interior tile in the archived PHerc. 139 raster convention."""
    if (
        grid.ndim != 3
        or grid.shape[-1] != 3
        or grid.dtype != np.float32
        or len(start) != 2
    ):
        raise ValueError("Expected float32 XYZ and a row / column origin")
    axes = []
    for pos, count, size, scale in zip(
        start, grid.shape[:2], canvas, scales, strict=True
    ):
        ax = axis(pos, count, size, scale)
        if not centered:
            ax = half(pos, scale)
        if not np.isfinite(ax).all() or ax.min() < 1 or ax.max() >= count - 2:
            raise ValueError("Insufficient padding")
        axes.append(ax)
    v, u = axes
    if mend.invalid(
        grid[int(v.min()) - 1 : int(v.max()) + 3, int(u.min()) - 1 : int(u.max()) + 3]
    ).any():
        raise ValueError("Invalid grid support")
    point, normal = linear_frame(grid, u, v, emulate=True)
    zyx = fma32(normal, OFFSETS, point)[..., ::-1]
    if not np.isfinite(zyx).all():
        raise ValueError("Non-finite ray")
    lo = np.floor(zyx.min(axis=(0, 1, 2))).astype(int)
    hi = np.floor(zyx.max(axis=(0, 1, 2))).astype(int) + 2
    values = mend.read_ct(ct_root, lo, hi)
    return sample32(values, zyx - lo.astype("f"))


def evaluate(path, online=False):
    if sha(PLAN) != "63e1a7c951ed7f3cc01a9674a16e1fce821569746172548e9ba1c556c8f89731":
        raise ValueError("Changed schedule")
    sites = [r for r in json.loads(PLAN.read_text())["sites"] if r["segment"] == "w043"]
    prepare_part(False, online)
    mesh = CACHE / MESH
    meta = json.loads((mesh / "meta.json").read_text())
    scale = meta["scale"][::-1]
    canvas = json.loads((CACHE / STACK / ".zattrs").read_text())["canvas_size"][::-1]
    layers = []
    for k in "xyz":
        with Image.open(mesh / (k + ".tif")) as image:
            layers.append(np.asarray(image))
    grid = np.stack(layers, -1)
    phase_yx = [
        phase(n, c, s) for n, c, s in zip(grid.shape[:2], canvas, scale, strict=True)
    ]
    pred = path / "predictions"
    pred.mkdir()
    files = []
    methods = ["centered", "half"]
    for i, r in enumerate(sites):
        for m in methods:
            data = render_tile(
                grid, canvas, scale, (r["y"], r["x"]), CACHE / CT, m == "centered"
            )
            name = f"predictions/{i:02}-{m}.raw"
            data.tofile(path / name)
            files.append(name)
    sealed = digest_list(path, files)
    (path / "predictions.sha256").write_text(sealed)
    if sealed != PRED.read_text():
        raise ValueError("Prediction hashes differ from the first transfer run")
    prepare_part(True, online)
    results = []
    for i, r in enumerate(sites):
        ref = np.fromfile(
            CACHE / STACK / f"0/0/{r['y'] // 128}/{r['x'] // 128}", dtype="u1"
        )
        row = {k: r[k] for k in ("y", "x", "band")}
        for m in methods:
            diff = np.abs(
                np.fromfile(pred / f"{i:02}-{m}.raw", dtype="u1").astype(int) - ref
            )
            row[m] = {
                "n": diff.size,
                "different": int(np.count_nonzero(diff)),
                "sum_abs": int(diff.sum()),
                "mae": float(diff.mean()),
                "peak": int(diff.max()),
            }
        results.append(row)
    if digest_list(path, files) != sealed:
        raise ValueError("Changed predictions")
    summary = {}
    for m in methods:
        t = {k: sum(r[m][k] for r in results) for k in ("n", "different", "sum_abs")}
        t.update(
            peak=max(r[m]["peak"] for r in results),
            mae=t["sum_abs"] / t["n"],
            fraction=t["different"] / t["n"],
        )
        summary[m] = t
    return {
        "grid": list(grid.shape),
        "canvas": canvas,
        "phase_yx": phase_yx,
        "sites": results,
        "summary": summary,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--online", action="store_true")
    cli.add_argument("--out", type=Path, default=ROOT / "outputs/w043-replay")
    cli.add_argument(
        "--verify", action="store_true", help="Recompute in a scratch directory"
    )
    args = cli.parse_args()
    with TemporaryDirectory() as d:
        dest = Path(d) if args.verify else args.out
        if not args.verify:
            dest.mkdir(parents=True)
        result = evaluate(dest, args.online)
        if args.verify:
            existing = json.loads((args.out / "metrics.json").read_text())
            if result != existing:
                raise ValueError("Unexpected metrics")
        else:
            (dest / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
            names = [str(p.relative_to(dest)) for p in dest.rglob("*") if p.is_file()]
            (dest / "manifest.sha256").write_text(digest_list(dest, names))
        print(result["summary"])


if __name__ == "__main__":
    main()
