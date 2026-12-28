"""Paired, prediction-first benchmark for directional TIFXYZ repair."""

import argparse
import json
import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

import fold_sites
import gapfill_reference
import native
from fold_mend import solve
from fold_report import write_report
from mend import invalid, read_ct, select
from repair_bench import aggregate, manifest, surface, write
from repair_figures import make_plate
from repair_sites import bounds, region
from sheet_repair import normals
from sources import CACHE, ROOT, digest_list, sha
from surface_distance import score_surface

CODE = [
    "fold_mend.py",
    "fold_sites.py",
    "fold_bench.py",
    "fold_report.py",
    "surface_distance.py",
    "sheet_repair.py",
    "mend.py",
    "repair_sites.py",
    "repair_bench.py",
    "repair_figures.py",
    "sources.py",
    "gapfill_reference.py",
    "native/__init__.py",
    "native/build.py",
    "native/runner.cpp",
    "native/Dockerfile",
    "requirements-repair.txt",
    "docs/folds/volumes.json",
    "docs/folds/sites.json",
]
METHODS = ("v1", "vc", "gapfill", "koiter_scaled", "seed", "guided")


def crop_input(raw, row):
    """Drop the center once from the largest window, then derive the smaller one."""
    y, x, r = row["y"], row["x"], row["radius"] + 7
    big = raw[y - r : y + r + 1, x - r : x + r + 1].copy()
    if big.shape != (2 * r + 1, 2 * r + 1, 3) or invalid(big).any():
        raise ValueError("Missing seven-ring support")
    _, mask = region(raw, row)
    big[5:-5, 5:-5][mask] = -1
    return big


def propose(big, old, koiter, ct, lo):
    """This function receives only redacted geometry, baseline candidates and CT."""
    broken = big[5:-5, 5:-5]
    h, w = broken.shape[:2]
    sl, missing = select(broken, [h // 2, w // 2])
    candidate, details, variants = solve(broken[sl], ct, lo)

    def completed(value):
        a = broken.copy()
        a[sl] = value
        return a

    gap, accepted, reason = gapfill_reference.compare(big, ct, lo)
    results = {
        "v1": completed(variants["v1"]),
        "vc": old,
        "gapfill": gap[5:-5, 5:-5],
        "koiter_scaled": koiter[5:-5, 5:-5],
        "seed": completed(variants["seed"]),
        "guided": completed(candidate),
    }
    known = ~invalid(broken)
    allow = {}
    for name, p in results.items():
        if not np.array_equal(broken[known], p[known]):
            raise ValueError(f"Changed observed coordinates for {name}")
        allow[name] = not invalid(p).any()
    if not allow["guided"] or not allow["v1"] or not allow["seed"]:
        raise ValueError("Invalid candidate")
    allow.update(
        gapfill=bool(accepted),
        guided=not details["reject"],
        v1=not variants["v1_info"]["reject"],
    )
    if missing.sum() != details["nodes"]:
        raise ValueError("Different support")
    return results, {
        "guided": details,
        "v1": variants["v1_info"],
        "allow": allow,
        "gapfill_note": reason,
    }


def slab_for(name, cut):
    lo, hi = bounds(cut)
    return read_ct(CACHE / fold_sites.VOLUMES[name]["volume"], lo, hi), lo


def score(tile, row, ref, mask, ct, lo):
    meta = json.loads((tile / "evidence.json").read_text())
    n = normals(ref.astype(float))[mask]
    sub = (np.arange(10) + 0.5) / 10 - 0.5
    uv = (
        np.argwhere(mask).T[:, :, None]
        + np.stack(np.meshgrid(sub, sub)).reshape(2, 1, 100)
    ).reshape(2, -1)
    expected = surface(ct, lo, ref, uv)
    scores = {}
    with np.load(tile / "candidates.npz", allow_pickle=False) as arrays:
        if tuple(arrays.files) != METHODS:
            raise ValueError("Unexpected candidate set")
        for k, p in arrays.items():
            if invalid(p).any():
                if meta["allow"][k]:
                    raise ValueError("Invalid accepted estimate")
                scores[k] = None
                continue
            if not np.array_equal(p[~mask], ref[~mask]):
                raise ValueError("Fixed points differ")
            e = (p.astype(float) - ref)[mask]
            d2 = np.sum(e**2, axis=1)
            dn = np.sum(e * n, axis=1)
            scores[k] = {
                "n": len(e),
                "sse": float(d2.sum()),
                "rmse": math.sqrt(d2.mean()),
                "outliers": int((d2 > 16).sum()),
                "peak": math.sqrt(d2.max()),
                "normal_sse": float(np.sum(dn**2)),
                "normal_mae": float(np.mean(abs(dn))),
                "texture_mae": float(
                    np.mean(abs(surface(ct, lo, p, uv) - expected), dtype=float)
                ),
                **score_surface(ref, p, mask),
            }
        third = "gapfill" if scores["gapfill"] else "vc"
        if not scores[third]:
            raise ValueError("Missing both visual comparators")
        make_plate(
            tile / "compare.png",
            f"{row['name']}  /  {row['kind']}  /  grid {row['y']}, {row['x']}",
            ct,
            lo,
            mask,
            {
                "Withheld mesh": ref,
                "CT Mend v1": arrays["v1"],
                ("Gapfill" if third == "gapfill" else "VC InpaintSurface"): arrays[
                    third
                ],
                "CT Mend v2": arrays["guided"],
            },
            fold_sites.VOLUMES[row["name"]]["micron"],
        )
    return {**row, **meta, "scores": scores, "image": tile.name + "/compare.png"}


def pooled(rows, key):
    stats = aggregate(rows, key)
    if not stats:
        return None
    den = stats["nodes"]
    stats["surface_rmse"] = math.sqrt(
        sum(r["scores"][key]["surface_sse"] for r in rows) / den
    )
    for field, tag in [("sse", "rmse_um"), ("surface_sse", "surface_rmse_um")]:
        stats[tag] = math.sqrt(
            sum(
                r["scores"][key][field] * fold_sites.VOLUMES[r["name"]]["micron"] ** 2
                for r in rows
            )
            / den
        )
    return stats


def paired(rows, key):
    cases = [r for r in rows if r["scores"][key] and r["scores"]["guided"]]
    both = [r for r in cases if r["allow"][key] and r["allow"]["guided"]]

    def compare(subset):
        return {
            "reference": pooled(subset, key),
            "guided": pooled(subset, "guided"),
            "wins": sum(
                r["scores"]["guided"]["sse"] < r["scores"][key]["sse"] for r in subset
            ),
            "surface_wins": sum(
                r["scores"]["guided"]["surface_sse"] < r["scores"][key]["surface_sse"]
                for r in subset
            ),
        }

    return {"proposals": compare(cases), "both_accepted": compare(both)}


def summarize(rows):
    pools = {
        "all": rows,
        "upper": [r for r in rows if r["quantile"] >= 0.97],
        "remaining": [r for r in rows if r["quantile"] < 0.97],
        **{s: [r for r in rows if r["name"] == s] for s in fold_sites.VOLUMES},
    }
    return {
        label: {key: paired(group, key) for key in METHODS}
        for label, group in pools.items()
    }


def run(batch, online=False):
    if batch.exists():
        raise FileExistsError(batch)
    folder = batch / "reports"
    folder.mkdir(parents=True)
    (folder / "checkpoint.md").write_text(
        "Fixed two-scroll 30-hole evaluation. Plan in docs/folds.md. Seal all numeric candidates before scoring.\n"
    )
    write(folder / "native.json", {"binary_sha256": native.binary_sha256()})
    (folder / "implementation.sha256").write_text(
        digest_list(ROOT, CODE + ["docs/folds/inputs.sha256"])
    )
    gapfill_reference.sources(online)
    rows = fold_sites.inputs(online)
    write(folder / "plan.json", rows)
    masked = [crop_input(fold_sites.mesh(r["name"]), r) for r in rows]
    raw = native.inpaint_batch([m[5:-5, 5:-5] for m in masked], methods=("upstream",))[
        "upstream"
    ]
    koiter = native.inpaint_batch(masked, methods=("koiter_scaled",))["koiter_scaled"]
    tiles = []
    for i, (row, big, vc, ko) in enumerate(zip(rows, masked, raw, koiter, strict=True)):
        tile = batch / f"{i:02d}-{row['name']}"
        tile.mkdir()
        tiles.append(tile)
        ct, lo = slab_for(row["name"], big[5:-5, 5:-5])
        data, meta = propose(big, vc, ko, ct, lo)
        np.savez(tile / "candidates.npz", **data)
        write(tile / "evidence.json", meta)
        print("Predicted", tile.name, flush=True)
    names = [f.relative_to(batch).as_posix() for t in tiles for f in t.iterdir()]
    locked = digest_list(batch, names)
    (folder / "predictions.sha256").write_text(locked)
    measurements = []
    for tile, row, big in zip(tiles, rows, masked, strict=True):
        ref, mask = region(fold_sites.mesh(row["name"]), row)
        ct, lo = slab_for(row["name"], big[5:-5, 5:-5])
        measurements.append(score(tile, row, ref, mask, ct, lo))
    if digest_list(batch, names) != locked:
        raise ValueError("Sealed predictions changed")
    groups = summarize(measurements)
    write(folder / "metrics.json", {"sites": measurements, "groups": groups})
    write_report(batch)
    (batch / "manifest.sha256").write_text(manifest(batch))
    print("Paired V1 and V2", groups["all"]["v1"])
    print(sha(batch / "manifest.sha256"), batch)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--online", action="store_true")
    cli.add_argument(
        "--name", default=datetime.now(UTC).strftime("folds-%Y%m%dT%H%M%S%fZ")
    )
    args = cli.parse_args()
    if args.name in (".", "..", "") or args.name != Path(args.name).name:
        cli.error("Use one fresh batch name")
    run(ROOT / "outputs" / args.name, args.online)
