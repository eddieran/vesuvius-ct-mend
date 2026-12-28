"""Sealed, paired comparisons for CT Mend v3. New and development sets stay separate."""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

import fold_sites
import gapfill_reference
import mend
import native
import repair_sites
import risk_mend
from fold_bench import crop_input
from repair_bench import manifest, write
from repair_figures import make_plate
from risk_gallery import write_gallery
from sources import BUCKET, CACHE, ROOT, digest_list, prepare, sha
from surface_distance import score_surface

DOC = ROOT / "docs/risk"
METHODS = ("v1", "guided", "guarded")
CODE = [
    "risk_mend.py",
    "risk_bench.py",
    "risk_gallery.py",
    "fold_mend.py",
    "fold_sites.py",
    "fold_bench.py",
    "repair_sites.py",
    "repair_bench.py",
    "mend.py",
    "sheet_repair.py",
    "surface_distance.py",
    "repair_figures.py",
    "native/__init__.py",
    "gapfill_reference.py",
    "sources.py",
    "docs/risk/sites.json",
    "docs/risk/volumes.json",
]


def load_plan(dev):
    if dev:
        old = repair_sites.registered("dev") + repair_sites.registered("holdout")
        plan = old + json.loads((fold_sites.DOC / "sites.json").read_text())
        return plan, {**repair_sites.volumes(), **fold_sites.VOLUMES}
    return json.loads((DOC / "sites.json").read_text()), json.loads(
        (DOC / "volumes.json").read_text()
    )


def inputs(online=False):
    sources = json.loads((DOC / "volumes.json").read_text())
    lock = DOC / "inputs.sha256"
    items = []
    for line in lock.read_text().splitlines():
        k = line.split("  ", 1)[1]
        if ".." in Path(k).parts or not any(
            k.startswith(s[root] + "/")
            for s in sources.values()
            for root in ("volume", "mesh")
        ):
            raise ValueError("Unexpected key")
        limit = 4 * 2**20 if "/segments/" in k else 65536 if "/." in k else 128**3
        items.append((k, BUCKET + k, limit))
    if len(items) > 2000:
        raise ValueError("Unexpected input count")
    prepare(items, lock, online)


def grid(name, sources):
    if name in ("w035", "w043"):
        return repair_sites.grid(name)
    return mend.read_mesh(CACHE / sources[name]["mesh"])[0]


def masked(row, src, dev):
    raw = grid(row["name"], src)
    if dev:
        cut, m = repair_sites.region(raw, row)
        cut[m] = -1
        return cut, None
    big = crop_input(raw, row)
    return big[5:-5, 5:-5], big


def read(cut, src):
    lo, hi = mend.bounds(cut)
    return mend.read_ct(CACHE / src["volume"], lo, hi), lo


def propose(cut, ct, lo):
    sl, m = mend.select(cut, [k // 2 for k in cut.shape[:2]])
    result, risk, aux = risk_mend.solve(cut[sl], ct, lo)
    pred = {}
    for key in METHODS:
        x = cut.copy()
        x[sl] = result if key == "guarded" else aux[key]
        if mend.invalid(x).any() or not np.array_equal(cut[sl][~m], x[sl][~m]):
            raise ValueError("Invalid completed grid")
        pred[key] = x
    return pred, {
        "risk": risk,
        "v1_info": aux["v1_info"],
        "v2_info": aux["v2_info"],
        "allow": {
            "v1": not aux["v1_info"]["reject"],
            "guided": not aux["v2_info"]["reject"],
            "guarded": not risk["reject"],
        },
    }


def predict(batch, plan, src, dev):
    masked_inputs = []
    unsupported = []
    for i, row in enumerate(plan):
        cut, big = masked(row, src, dev)
        sl, _ = mend.select(cut, [n // 2 for n in cut.shape[:2]])
        check = risk_mend.preflight(cut[sl])
        if check["reason"]:
            unsupported.append({"index": i, **row, **check})
        else:
            masked_inputs.append((i, cut, big))
    vc = (
        [None] * len(masked_inputs)
        if dev
        else native.inpaint_batch(
            [a for _, a, _ in masked_inputs], methods=("upstream",)
        )["upstream"]
    )
    tiles = []
    for (i, cut, big), original in zip(masked_inputs, vc, strict=True):
        row = plan[i]
        ct, lo = read(cut, src[row["name"]])
        pred, details = propose(cut, ct, lo)
        if not dev:
            g, ok, note = gapfill_reference.compare(big, ct, lo)
            pred.update(vc=original, gapfill=g[5:-5, 5:-5])
            details["gapfill_note"] = note
            details["allow"].update(
                vc=not mend.invalid(original).any(), gapfill=bool(ok)
            )
        tile = batch / f"{i:02}-{row['name']}"
        tile.mkdir()
        np.savez(tile / "candidates.npz", **pred)
        write(tile / "evidence.json", details)
        tiles.append((i, tile))
        print("Predicted", tile.name, flush=True)
    write(batch / "reports/unsupported.json", unsupported)
    return tiles, unsupported


def measure(p, ref, m):
    known = ~m
    if not np.array_equal(p[known], ref[known]):
        raise ValueError("Fixed coordinates changed")
    if mend.invalid(p).any():
        return None
    sq = np.sum((p[m].astype(float) - ref[m]) ** 2, axis=1)
    surf = score_surface(ref, p, m)
    return {
        "n": len(sq),
        "sse": float(sq.sum()),
        "rmse": float(np.sqrt(sq.mean())),
        "peak": float(np.sqrt(sq.max())),
        "outliers": int((sq > 16).sum()),
        **surf,
    }


def evaluate(tile, index, row, src, dev):
    name = row["name"]
    details = json.loads((tile / "evidence.json").read_text())
    ref, m = repair_sites.region(grid(name, src), row)
    with np.load(tile / "candidates.npz", allow_pickle=False) as a:
        p = dict(a)
    scores = {k: measure(v, ref, m) for k, v in p.items()}
    if any(not scores[k] and (k in METHODS or details["allow"][k]) for k in p):
        raise ValueError("Missing method output")
    if dev:
        old = "fold-development-v2" if index < 33 else "folds-external-v2"
        i = index if index < 9 else index - 9 if index < 33 else index - 33
        with np.load(
            ROOT / f"outputs/{old}/{i:02}-{name}/candidates.npz", allow_pickle=False
        ) as a:
            for k in ("guided", "v1"):
                np.testing.assert_array_equal(p[k], a[k])
    else:
        cut = ref.copy()
        cut[m] = -1
        ct, lo = read(cut, src[name])
        other = "gapfill" if scores["gapfill"] else "vc"
        if not scores[other]:
            raise ValueError("No comparator available")
        label = "Gapfill" if other == "gapfill" else "VC3D Inpaint"
        make_plate(
            tile / "compare.png",
            f"{name}  /  {row['kind']}  /  grid {row['y']}, {row['x']}",
            ct,
            lo,
            m,
            {
                "Withheld mesh": ref,
                label: p[other],
                "CT Mend v2": p["guided"],
                "CT Mend v3": p["guarded"],
            },
            src[name]["micron"],
        )
    return {
        "index": index,
        **row,
        **details,
        "scores": scores,
        "image": None if dev else tile.name + "/compare.png",
    }


def metrics(rows, key):
    if not rows:
        return None
    vals = [r["scores"][key] for r in rows]
    n = sum(s["n"] for s in vals)
    return {
        "cases": len(rows),
        "n": n,
        "peak": max(s["peak"] for s in vals),
        "outliers": sum(s["outliers"] for s in vals),
        "rmse": (sum(s["sse"] for s in vals) / n) ** 0.5,
        "surface_rmse": (sum(s["surface_sse"] for s in vals) / n) ** 0.5,
        "over10": [r["index"] for r in rows if r["scores"][key]["peak"] > 10],
    }


def summary(rows):
    keys = list(rows[0]["scores"])
    accepted = {k: [r for r in rows if r["allow"][k]] for k in keys}

    def compare(pool, k):
        if not pool:
            return None
        return {
            "baseline": metrics(pool, k),
            "v3": metrics(pool, "guarded"),
            "wins": sum(
                r["scores"][k]["sse"] > r["scores"]["guarded"]["sse"] for r in pool
            ),
            "surface_wins": sum(
                r["scores"][k]["surface_sse"] > r["scores"]["guarded"]["surface_sse"]
                for r in pool
            ),
        }

    n = len(accepted["guarded"])
    matched = sorted(
        accepted["guided"], key=lambda r: (-r["v2_info"]["support"], r["index"])
    )[:n]
    return {
        "cases": len(rows),
        "proposals": {
            k: compare([r for r in rows if r["scores"][k]], k)
            for k in keys
            if k != "guarded"
        },
        "accepted": {k: metrics(accepted[k], k) for k in keys},
        "both": {
            k: compare([r for r in accepted[k] if r["allow"]["guarded"]], k)
            for k in keys
            if k != "guarded"
        },
        "v2_top_support_same_count": metrics(matched, "guided"),
        "v2_over10_flagged": [
            r["index"]
            for r in accepted["guided"]
            if not r["allow"]["guarded"] and r["scores"]["guided"]["peak"] > 10
        ],
        "extra_flags": [
            r["index"] for r in accepted["guided"] if not r["allow"]["guarded"]
        ],
    }


def run(batch, dev=False, online=False):
    batch.mkdir()
    report = batch / "reports"
    report.mkdir()
    (report / "checkpoint.md").write_text(
        ("Development on old 63." if dev else "New 30, include all unsupported.")
        + " Seal all predictions before scoring.\n"
    )
    plan, src = load_plan(dev)
    if not dev:
        inputs(online)
        gapfill_reference.sources(online)
        write(report / "native.json", {"binary_sha256": native.binary_sha256()})
        if plan != [r for name in src for r in fold_sites.plan(name, grid(name, src))]:
            raise ValueError("Pre-selected sites changed")
    write(report / "plan.json", plan)
    files = CODE + ([] if dev else ["docs/risk/inputs.sha256"])
    (report / "implementation.sha256").write_text(digest_list(ROOT, files))
    tiles, unsupported = predict(batch, plan, src, dev)
    names = ["reports/unsupported.json"] + [
        f.relative_to(batch).as_posix() for _, tile in tiles for f in tile.iterdir()
    ]
    lock = digest_list(batch, names)
    (report / "predictions.sha256").write_text(lock)
    rows = [evaluate(t, i, plan[i], src, dev) for i, t in tiles]
    if digest_list(batch, names) != lock:
        raise ValueError("Changed predictions")
    groups = {"all": summary(rows)}
    for name in sorted({r["name"] for r in rows}):
        groups[name] = summary([r for r in rows if r["name"] == name])
    write(
        report / "metrics.json",
        {"groups": groups, "sites": rows, "unsupported": unsupported},
    )
    if not dev:
        write_gallery(batch, rows, unsupported)
    (batch / "manifest.sha256").write_text(manifest(batch))
    print(sha(batch / "manifest.sha256"), batch)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dev", action="store_true")
    cli.add_argument("--online", action="store_true")
    cli.add_argument(
        "--name", default=datetime.now(UTC).strftime("risk-%Y%m%dT%H%M%S%fZ")
    )
    args = cli.parse_args()
    if args.name in ("", ".", "..") or Path(args.name).name != args.name:
        cli.error("Expected a fresh batch name")
    run(ROOT / "outputs" / args.name, args.dev, args.online)
