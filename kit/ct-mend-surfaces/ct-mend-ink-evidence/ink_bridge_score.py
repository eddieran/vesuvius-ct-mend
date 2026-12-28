"""Paired geometry and ink audit after predictions are sealed, separate from inference."""

import argparse
import json
from pathlib import Path

import numpy as np
import zarr

import ink_bridge_sites as first
import ink_t2_sites as second
import mend
from audit import agreement
from geometry import MESH
from ink_bridge_control import check
from repair_bench import manifest, write
from risk_bench import measure
from sources import ANNOTATIONS, CACHE, ROI, ROOT, prepare, sha, supervision

METHODS = ("mend", "vc", "gapfill", "prior")
CONTROL = ("intact", "archive")


def pixel_tags(t2):
    step = second.STEP if t2 else 0.05
    tags = second.masks() if t2 else first.masks()
    y, x = [
        np.floor((np.arange(a.start, a.stop) + 0.5) * step + 0.5).astype(int)
        for a in ROI
    ]
    return tags[np.ix_(y, x)]


def labels(t2, online=False):
    if t2:
        return None
    prepare(supervision(), ROOT / "audit.sha256", online)

    def binary(k):
        z = zarr.open_array(CACHE / ANNOTATIONS / f"{k}.zarr/0", mode="r")
        if z.shape != (5820, 5240):
            raise ValueError("Wrong canvas")
        v = z[ROI]
        if v.shape != (1024, 1024) or not np.isin(v, [0, 255]).all():
            raise ValueError("Wrong annotation")
        return v == 255

    return binary("inklabels"), binary("supervision")


def score_region(use, scores, lab):
    n = int(use.sum())
    base = scores["intact"][use]
    archive = scores["archive"][use]

    def compare(a, b):
        return {
            "flips": int(np.count_nonzero((a >= 0.5) != (b >= 0.5))),
            "mae": float(np.mean(abs(a - b), dtype=float)) if n else None,
        }

    rows = {}
    for k, img in scores.items():
        value = img[use]
        rows[k] = {
            "vs_intact": compare(value, base),
            "vs_archive": compare(value, archive),
            "supervision": agreement(img, lab[0], use & lab[1])
            if lab is not None
            else None,
        }
    return {
        "pixels": n,
        "supervised": int((lab[1] & use).sum()) if lab is not None else None,
        "methods": rows,
    }


def checked_scores(path):
    a = np.load(path, allow_pickle=False)
    if (
        a.shape != (1024, 1024)
        or not np.isfinite(a).all()
        or a.min() < 0
        or a.max() > 1
    ):
        raise ValueError("Invalid ink output")
    return a


def subsets(sites):
    def shared(*methods):
        return [r["index"] for r in sites if all(r["allow"][k] for k in methods)]

    return {
        "all": shared(),
        "common": shared("mend", "vc", "gapfill"),
        **{k: shared(k) for k in METHODS},
        **{"mend_" + k: shared("mend", k) for k in METHODS[1:]},
    }


def pooled(rows, k):
    v = [r["geometry"][k] for r in rows]
    if any(a is None for a in v) or not v:
        return None
    n = sum(a["n"] for a in v)
    return {
        "n": n,
        "rmse": (sum(a["sse"] for a in v) / n) ** 0.5,
        "surface_rmse": (sum(a["surface_sse"] for a in v) / n) ** 0.5,
        "peak": max(a["peak"] for a in v),
        "over10": [r["index"] for r in rows if r["geometry"][k]["peak"] > 10],
    }


def evaluate(batch, t2, online=False):
    reports = batch / "reports"
    pred = batch / "predictions"
    ctrl = batch / "control"
    primary = check(batch, t2)
    seal = (reports / "control.sha256").read_text()
    meta = json.loads((ctrl / "metrics.json").read_text())
    if (
        manifest(ctrl) != seal
        or meta["t2"] != t2
        or meta["prediction_seal"] != primary
        or meta["control_code"] != sha(ROOT / "ink_bridge_control.py")
    ):
        raise ValueError("Changed control")
    info = json.loads((pred / "decisions.json").read_text())
    plan = second.sites() if t2 else first.sites()
    if [{k: r[k] for k in plan[0]} for r in info["sites"]] != plan:
        raise ValueError("Changed site list")
    tags = pixel_tags(t2)
    valid = info["numeric"]
    scores = {k: checked_scores(pred / (k + "-scores.npy")) for k in valid}
    scores.update({k: checked_scores(ctrl / (k + "-scores.npy")) for k in CONTROL})
    if set(valid) != set(METHODS):
        raise ValueError(
            "Not all candidates complete. Report incomplete methods separately."
        )
    full = second.grid() if t2 else mend.read_mesh(CACHE / MESH)[0]
    withheld = second.masks() if t2 else first.masks()
    with np.load(pred / "geometry.npz", allow_pickle=False) as f:
        grids = {k: f[k] for k in METHODS}
    if any(
        not np.array_equal(g[withheld == 0], full[withheld == 0], equal_nan=True)
        for g in grids.values()
    ):
        raise ValueError("Changed measured coordinates")
    lab = labels(t2, online)
    rows = []
    for r in info["sites"]:
        sl = first.box(r, 2)
        m = withheld[sl] == r["index"] + 1
        geom = {k: measure(g[sl], full[sl], m) for k, g in grids.items()}
        rows.append(
            {
                **r,
                "geometry": geom,
                "ink": score_region(tags == r["index"] + 1, scores, lab),
            }
        )
    parts = {}
    for k, ids in subsets(rows).items():
        subset = [r for r in rows if r["index"] in ids]
        parts[k] = {
            "indices": ids,
            "geometry": {j: pooled(subset, j) for j in METHODS},
            "ink": score_region(
                np.isin(tags, np.array(ids, dtype=int) + 1), scores, lab
            ),
        }
    if (
        manifest(ctrl) != seal
        or manifest(pred) != (reports / "predictions.sha256").read_text()
    ):
        raise ValueError("Changed during audit")
    return {
        "revision": 2 if t2 else 1,
        "control": meta,
        "sites": rows,
        "subsets": parts,
        "full_roi": score_region(np.ones_like(tags, dtype=bool), scores, lab),
        "audit_code": sha(Path(__file__)),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("batch", type=Path)
    cli.add_argument("--t2", action="store_true")
    cli.add_argument("--online", action="store_true")
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    target = args.batch / "reports/metrics.json"
    result = evaluate(args.batch, args.t2, args.online)
    if args.verify:
        if result != json.loads(target.read_text()):
            raise ValueError("Changed score")
    else:
        if target.exists() or (args.batch / "manifest.sha256").exists():
            raise FileExistsError(target)
        write(target, result)
    group = result["subsets"]["common"]
    print(
        "COMMON",
        len(group["indices"]),
        group["ink"]["pixels"],
        group["ink"]["supervised"],
    )
    for k, r in group["ink"]["methods"].items():
        print(
            k,
            (group["geometry"].get(k) or {}).get("rmse"),
            r["vs_intact"],
            r["supervision"],
        )
