"""Offline blocked, paired TIFXYZ benchmark. Never use reference coordinates in fitting."""

import argparse
import json
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import ndimage

import gapfill_reference
import native
from edge_ablation import lift, probe
from mend import invalid, read_ct, select
from repair_baseline import inpaint
from repair_figures import make_plate
from repair_sites import DOC, bounds, grid, objects, region, registered, volumes
from sheet_repair import estimate, normals
from sources import BUCKET, CACHE, ROOT, digest_list, prepare, sha

CODE = [
    "repair_sites.py",
    "repair_bench.py",
    "sheet_repair.py",
    "mend.py",
    "edge_ablation.py",
    "repair_baseline.py",
    "repair_figures.py",
    "gapfill_reference.py",
    "native/__init__.py",
    "native/runner.cpp",
    "native/Dockerfile",
    "native/build.py",
    "requirements-repair.txt",
    "docs/repair/volumes.json",
    "geometry.py",
    "sources.py",
    "curvature.py",
]


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def inputs(part, online):
    rows = registered(part)
    source = volumes()
    lock = DOC / (part + ".sha256")
    with tempfile.TemporaryDirectory() as t:
        files = {
            source[r["name"]]["mesh"] + "/" + s: 2**21
            for r in rows
            for s in ("meta.json", "x.tif", "y.tif", "z.tif")
        }
        pre = Path(t) / "pre.sha256"
        pre.write_text(
            "".join(
                s + "\n"
                for s in lock.read_text().splitlines()
                if s.split("  ")[1] in files
            )
        )
        prepare([(k, BUCKET + k, n) for k, n in files.items()], pre, online)
    prepare([(k, BUCKET + k, n) for k, n in objects(rows).items()], lock, online)
    gapfill_reference.sources(online)
    for name in {r["name"] for r in rows}:
        meta = json.loads((CACHE / source[name]["mesh"] / "meta.json").read_text())
        if not np.allclose(meta["scale"], [0.05, 0.05]):
            raise ValueError("Unexpected mesh scale")
    return rows


def masked(row):
    m = grid(row["name"])
    points, mask = region(m, row)
    points[mask] = -1
    # Supply up to seven rings for methods that request a larger context.
    r = row["radius"] + 7
    y, x = row["y"], row["x"]
    ext = np.full((2 * r + 1, 2 * r + 1, 3), -1, np.float32)
    a, b = max(0, y - r), max(0, x - r)
    chunk = m[a : y + r + 1, b : x + r + 1]
    u, v = a - y + r, b - x + r
    ext[u : u + len(chunk), v : v + chunk.shape[1]] = chunk
    ext[5:-5, 5:-5] = points
    return points, mask, ext


def predict(row, old, koiter):
    broken, mask, padded = masked(row)
    lo, hi = bounds(broken)
    ct = read_ct(CACHE / volumes()[row["name"]]["volume"], lo, hi)
    crop, sub = select(broken, np.array(mask.shape) // 2)
    cut = broken[crop].copy()
    before = perf_counter()
    guided, info, ab = estimate(cut, ct, lo)
    seconds = perf_counter() - before

    def complete(m):
        full = broken.copy()
        full[crop] = m
        return full

    results = {"vc": old, "scipy": inpaint(broken), "guided": complete(guided)}
    results.update({k: complete(a) for k, a in ab.items()})
    plate = ab["plate"].astype(float)
    delta, w = probe(plate, sub, ct, lo, size=10, depth=8, sigma=2.0)
    results["edge"] = complete(lift(plate, sub, delta, w, strength=1.0))
    for key, value in koiter.items():
        results[key] = value[5:-5, 5:-5]
    base, accepted, note = gapfill_reference.compare(padded, ct, lo)
    results["gapfill"] = base[5:-5, 5:-5]
    allow = {}
    for k, p in results.items():
        if not np.array_equal(p[~mask], broken[~mask]):
            raise ValueError(f"Observed vertex changed by {k}")
        allow[k] = not invalid(p).any()
    allow["gapfill"] = bool(accepted)
    allow["guided"] = not info["reject"]
    return results, {"allow": allow, "guided": info, "gapfill_note": note}, seconds


def surface(ct, origin, p, uv):
    xyz = np.stack(
        [ndimage.map_coordinates(z, uv, order=1) for z in np.moveaxis(p, -1, 0)]
    )
    coords = xyz[::-1] - origin[:, None]
    if (coords < 0).any() or (coords >= np.array(ct.shape)[:, None] - 1).any():
        raise ValueError("Surface outside CT")
    return ndimage.map_coordinates(ct, coords, order=1, output=np.float32)


def score(row, tile, allow):
    ref, mask = region(grid(row["name"]), row)
    cut = ref.copy()
    cut[mask] = -1
    lo, hi = bounds(cut)
    ct = read_ct(CACHE / volumes()[row["name"]]["volume"], lo, hi)
    normal = normals(ref.astype(float))[mask]
    # Every hidden node owns an equal half-open unit cell. Sample 10x10 centers.
    sub = (np.arange(10) + 0.5) / 10 - 0.5
    uv = (
        np.argwhere(mask).T[:, :, None]
        + np.stack(np.meshgrid(sub, sub)).reshape(2, 1, 100)
    ).reshape(2, -1)
    intensities = surface(ct, lo, ref, uv)
    scores = {}
    with np.load(tile / "candidates.npz", allow_pickle=False) as arrays:
        for k, p in arrays.items():
            if invalid(p).any():
                if allow[k]:
                    raise ValueError("Invalid accepted output")
                scores[k] = None
                continue
            diff = (p.astype(float) - ref)[mask]
            e = np.sum(diff * diff, axis=-1)
            dn = np.sum(diff * normal, axis=-1)
            ct_diff = surface(ct, lo, p, uv) - intensities
            scores[k] = {
                "n": len(e),
                "sse": float(e.sum()),
                "rmse": float(np.sqrt(e.mean())),
                "outliers": int((e > 16).sum()),
                "peak": float(np.sqrt(e.max())),
                "normal_mae": float(np.mean(abs(dn))),
                "normal_sse": float(np.sum(dn**2)),
                "texture_mae": float(np.mean(abs(ct_diff), dtype=float)),
            }
        if not invalid(arrays["vc"]).any():
            make_plate(
                tile / "compare.png",
                f"{row['name']}     /     {row['kind']}     /     grid {row['y']}, {row['x']}",
                ct,
                lo,
                mask,
                {
                    "Withheld mesh": ref,
                    "VC InpaintSurface": arrays["vc"],
                    "Thin plate": arrays["plate"],
                    "Curved CT": arrays["guided"],
                },
                volumes()[row["name"]]["micron"],
            )
    return scores


def aggregate(rows, method):
    a = [r["scores"][method] for r in rows]
    if not a:
        return None
    n = sum(x["n"] for x in a)
    sse = sum(x["sse"] for x in a)
    normal = sum(x["normal_sse"] for x in a)
    result = {
        "cases": len(a),
        "nodes": n,
        "rmse": float(np.sqrt(sse / n)),
        "outliers": sum(x["outliers"] for x in a),
        "peak": max(x["peak"] for x in a),
        "tangent_rmse": float(np.sqrt(max(0, sse - normal) / n)),
    }
    for key in ["normal_mae", "texture_mae"]:
        result[key] = sum(x["n"] * x[key] for x in a) / n
    return result


def summary(rows):
    groups = {}
    for key in rows[0]["scores"]:
        available = [r for r in rows if r["scores"][key] is not None]
        accepted = [r for r in available if r["allow"][key] and r["allow"]["guided"]]

        def compare(pool, key=key):
            return {
                "reference": aggregate(pool, key),
                "guided": aggregate(pool, "guided"),
                "wins": sum(
                    r["scores"]["guided"]["sse"] < r["scores"][key]["sse"] for r in pool
                ),
            }

        groups[key] = {
            "proposals": compare(available),
            "both_accepted": compare(accepted),
        }
    return groups


def manifest(out):
    return digest_list(
        out,
        [
            p.relative_to(out).as_posix()
            for p in out.rglob("*")
            if p.is_file() and p != out / "manifest.sha256" and p.name != ".DS_Store"
        ],
    )


def run(out, part, online=False):
    if out.exists():
        raise FileExistsError(out)
    reports = out / "reports"
    reports.mkdir(parents=True)
    (reports / "checkpoint.md").write_text(
        f"# {part} TIFXYZ repair\n\nFixed sites in docs/repair. All estimates sealed before scoring.\n"
    )
    (reports / "implementation.sha256").write_text(
        digest_list(
            ROOT, [*CODE, f"docs/repair/{part}.json", f"docs/repair/{part}.sha256"]
        )
    )
    write(reports / "native.json", {"binary_sha256": native.binary_sha256()})
    rows = inputs(part, online)
    write(reports / "plan.json", rows)
    old = native.inpaint_batch([masked(r)[0] for r in rows], methods=("upstream",))[
        "upstream"
    ]
    ext = native.inpaint_batch(
        [masked(r)[2] for r in rows], methods=("koiter", "koiter_scaled")
    )
    times = []
    tiles = []
    for i, row in enumerate(rows):
        tile = out / f"{i:02d}-{row['name']}"
        tile.mkdir()
        tiles.append(tile)
        predictions, meta, seconds = predict(
            row, old[i], {k: v[i] for k, v in ext.items()}
        )
        times.append(seconds)
        np.savez(tile / "candidates.npz", **predictions)
        write(tile / "evidence.json", meta)
        print("Sealed", tile.name, flush=True)
    locked = [p.relative_to(out).as_posix() for t in tiles for p in t.iterdir()]
    seal = digest_list(out, locked)
    (reports / "predictions.sha256").write_text(seal)
    write(reports / "timing.json", times)
    measured = []
    for row, tile in zip(rows, tiles, strict=True):
        meta = json.loads((tile / "evidence.json").read_text())
        scores = score(row, tile, meta["allow"])
        measured.append({**row, **meta, "scores": scores})
    if digest_list(out, locked) != seal:
        raise ValueError("Predictions changed during evaluation")
    combined = summary(measured)
    by_name = {
        n: summary([r for r in measured if r["name"] == n])
        for n in sorted({r["name"] for r in measured})
    }
    write(
        reports / "metrics.json",
        {"all_sites": combined, "groups": by_name, "sites": measured},
    )
    (out / "manifest.sha256").write_text(manifest(out))
    for k, v in combined.items():
        print(k, v["proposals"]["reference"])
    print(sha(out / "manifest.sha256"), out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", choices=["dev", "holdout"])
    parser.add_argument("--online", action="store_true")
    args = parser.parse_args()
    run(
        ROOT
        / "outputs"
        / datetime.now(UTC).strftime(f"repair-{args.cohort}-%Y%m%dT%H%M%S%fZ"),
        args.cohort,
        args.online,
    )
