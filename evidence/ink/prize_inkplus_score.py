"""Recompute the intervention ledger from the frozen local experiment or check counts."""

import argparse
import json
import math
from pathlib import Path

METHODS = ("mend", "vc", "plate", "mix", "median", "intact")
GROUPS = ("north", "south", "east", "west")
CORNERS = ("nw", "ne", "se", "sw")
METRICS = ("pixels", "runs21")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def metrics(c):
    require(
        len(c) == 4 and all(type(n) is int and n >= 0 for n in c), "Malformed counts"
    )
    tp, fp, fn, _tn = c
    d = 5 * tp + 4 * fp + fn
    return {"counts": c, "f05": 5 * tp / d if d else None}


def compare(label, valid, predictions, scope):
    import numpy as np

    from prize_ink import continuous

    require(
        label.shape == valid.shape
        and label.dtype == valid.dtype == bool
        and all(
            p.shape == valid.shape and p.dtype == bool for p in predictions.values()
        ),
        "Expected matching binary maps",
    )
    require(scope in METRICS and set(predictions) == set(METHODS), "Invalid comparison")

    def select(a):
        if scope == "pixels":
            return a[valid]
        return np.concatenate([continuous(a, i)[continuous(valid, i)] for i in (0, 1)])

    y = select(label)
    counts = {}
    for name, a in predictions.items():
        p = select(a)
        t = int((p & y).sum())
        f = int((p & ~y).sum())
        counts[name] = [t, f, int(y.sum()) - t, int((~y).sum()) - f]
    return counts


def aggregate(rows):
    totals = {
        "sites": len(rows),
        "passes": sum(r["accepted"] for r in rows),
        "supervised": sum(bool(sum(r["pixels"]["mend"])) for r in rows),
        "positive": sum(
            bool(r["pixels"]["mend"][0] + r["pixels"]["mend"][2]) for r in rows
        ),
    }
    for scope in METRICS:
        values = {k: [0] * 4 for k in METHODS}
        for r in rows:
            require(set(r[scope]) == set(METHODS), "Missing method")
            denominators = set()
            for k, c in r[scope].items():
                metrics(c)
                denominators.add((c[0] + c[2], c[1] + c[3]))
                require(
                    sum(c) <= (10000 if scope == "pixels" else 16000),
                    "Too many samples",
                )
                values[k] = [a + b for a, b in zip(values[k], c, strict=True)]
            require(len(denominators) == 1, "Mismatched support")
        totals[scope] = {k: metrics(v) for k, v in values.items()}
    totals["threshold_differences"] = {
        k: sum(r["diff"][k] for r in rows) for k in METHODS[:-1]
    }
    totals["rmse_voxels"] = {
        k: math.sqrt(math.fsum(r["squared_xyz"][k] for r in rows) / (len(rows) * 25))
        if rows
        else None
        for k in METHODS[:4]
    }
    return totals


def summarize(rows, diagonal=False):
    groups = CORNERS if diagonal else GROUPS
    names = CORNERS if diagonal else (*GROUPS, "centre")
    n = 144 if diagonal else 145
    require(
        len(rows) == n and len({(r["y"], r["x"]) for r in rows}) == n,
        "Bad site set",
    )
    shifts = dict(
        zip(
            (*GROUPS, "centre", *CORNERS),
            (
                (-1, 0),
                (1, 0),
                (0, 1),
                (0, -1),
                (0, 0),
                (-1, -1),
                (-1, 1),
                (1, 1),
                (1, -1),
            ),
            strict=True,
        )
    )
    intended = [
        (g, y, x)
        for g in names
        for y in range(11, 284, 8)
        for x in range(8, 255, 8)
        if 64 <= y * 20 - 2432 - shifts[g][0] * 1024 <= 960
        and 64 <= x * 20 - 2048 - shifts[g][1] * 1024 <= 960
    ]
    require(
        [(r["group"], r["y"], r["x"]) for r in rows] == intended,
        "Unregistered site or rank",
    )
    for r in rows:
        require(
            type(r["accepted"]) == bool
            and set(r["diff"]) == set(METHODS[:-1])
            and all(type(n) is int and 0 <= n <= 10000 for n in r["diff"].values())
            and set(r["squared_xyz"]) == set(METHODS[:4])
            and all(math.isfinite(v) and v >= 0 for v in r["squared_xyz"].values()),
            "Bad diagnostics",
        )
    primary = [r for r in rows if r["group"] in groups]
    blocks = {g: aggregate([r for r in rows if r["group"] == g]) for g in names}
    require(
        [s["sites"] for s in blocks.values()]
        == ([36] * 4 if diagonal else [30] * 4 + [25]),
        "Bad block sizes",
    )
    return {
        "new": aggregate(primary),
        "new_pass": aggregate([r for r in primary if r["accepted"]]),
        "blocks": blocks,
        "omit_one": {
            g: aggregate([r for r in primary if r["group"] != g]) for g in groups
        },
    }


def labels():
    import numpy as np
    import zarr

    from sources import ANNOTATIONS, CACHE, ROOT, prepare, supervision

    prepare(supervision(), ROOT / "audit.sha256", False)
    for name in ("inklabels", "supervision"):
        a = zarr.open_array(CACHE / ANNOTATIONS / (name + ".zarr") / "0", mode="r")[:]
        require(
            a.shape == (5820, 5240) and np.isin(a, [0, 255]).all(), "Unexpected labels"
        )
        yield a == 255


def cohort(diagonal):
    if diagonal:
        from prize_inkplus_corners import PLAN, WORK
        from prize_inkplus_corners import site_rows as sites
        from prize_inkplus_diagonal import PIN
    else:
        from prize_inkplus_data import PLAN, WORK, sites
        from prize_inkplus_run import PIN
    return PLAN, WORK, PIN, sites


def check_seals(diagonal=False):
    PLAN, WORK, PIN, sites = cohort(diagonal)
    from repair_bench import manifest
    from sources import CACHE, ROOT, sha

    plan = json.loads((WORK / "plan.json").read_text())
    require(
        sha(WORK / "plan.json") == PIN
        and plan["jobs"] == list(sites())
        and plan["plan"] == sha(PLAN),
        "Protocol drift",
    )
    for stage in ("masked", "control"):
        require(
            (WORK / (stage + ".sha256")).read_text() == manifest(WORK / stage),
            "Prediction drift",
        )
        require(
            len(list((WORK / stage).glob("*.npz"))) == len(list(sites())),
            "Incomplete predictions",
        )
    for name, base in [("assets", CACHE), ("code", ROOT)]:
        for line in (WORK / (name + ".sha256")).read_text().splitlines():
            h, k = line.split("  ", 1)
            require(sha(base / k) == h, "Changed input " + k)


def evaluate(diagonal):
    import numpy as np

    from curvature import SEGMENTS, load_mesh
    from prize_inkplus_data import masked
    from sources import MODEL_SHA, ROOT, sha

    PLAN, WORK, _, sites = cohort(diagonal)
    check_seals(diagonal)
    mesh = load_mesh(SEGMENTS["w035"])
    ink, supervised = labels()
    rows = []
    for i, row in enumerate(sites()):
        y, x = row["y"] * 20, row["x"] * 20
        region = np.s_[y - 50 : y + 50, x - 50 : x + 50]
        label, valid = ink[region], supervised[region]
        truth = masked(mesh, row, False)[3:8, 3:8].astype(float)
        with (
            np.load(WORK / f"masked/{i:03}.npz", allow_pickle=False) as a,
            np.load(WORK / f"control/{i:03}.npz", allow_pickle=False) as b,
        ):
            pred = {k: a[k] >= 0.5 for k in METHODS[:-1]}
            pred["intact"] = b["intact"] >= 0.5
            se = {k: float(np.square(a["xyz_" + k] - truth).sum()) for k in METHODS[:4]}
            accepted = bool(a["accepted"])
        counts = {scope: compare(label, valid, pred, scope) for scope in METRICS}
        diff = {
            k: int(np.count_nonzero(pred[k] != pred["intact"])) for k in METHODS[:-1]
        }
        rows.append(
            {**row, **counts, "accepted": accepted, "diff": diff, "squared_xyz": se}
        )
    check_seals(diagonal)
    return {
        "plan": sha(PLAN),
        "model": MODEL_SHA,
        "annotations": sha(ROOT / "audit.sha256"),
        "seals": {
            k: sha(WORK / (k + ".sha256"))
            for k in (
                "masked",
                "control",
                "assets",
                "code",
                "chunks",
                "masked-inputs",
                "control-inputs",
            )
        },
        "rows": rows,
        "summary": summarize(rows, diagonal),
    }


def combined(report):
    for key in ("axial", "diagonal"):
        require(
            summarize(report[key]["rows"], key == "diagonal") == report[key]["summary"],
            "Recomputed cohort totals differ",
        )
    for key in ("model", "annotations"):
        require(report["axial"][key] == report["diagonal"][key], "Different reference")
    for key in ("axial", "diagonal"):
        seals = report[key]["seals"]
        require(
            set(seals)
            == {
                "assets",
                "control",
                "masked",
                "control-inputs",
                "masked-inputs",
                "chunks",
                "code",
            }
            and all(
                len(h) == 64 and all(c in "0123456789abcdef" for c in h)
                for h in seals.values()
            )
            and seals["masked-inputs"] != seals["control-inputs"],
            "Invalid batch fingerprints",
        )
    rows = report["axial"]["rows"] + report["diagonal"]["rows"]
    require(len({(r["y"], r["x"]) for r in rows}) == 289, "Duplicate location")
    new = [r for r in rows if r["group"] != "centre"]
    return {
        "new": aggregate(new),
        "new_pass": aggregate([r for r in new if r["accepted"]]),
        "blocks": {
            **report["axial"]["summary"]["blocks"],
            **report["diagonal"]["summary"]["blocks"],
        },
        "omit_one": {
            g: aggregate([r for r in new if r["group"] != g])
            for g in (*GROUPS, *CORNERS)
        },
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", type=Path)
    args = p.parse_args()
    if args.check:
        report = json.loads(args.check.read_text())
    else:
        from prize_inkplus_data import DOCS
        from prize_inkplus_run import seal

        check_seals(False)
        check_seals(True)
        report = {k: evaluate(k == "diagonal") for k in ("axial", "diagonal")}
        report["combined"] = combined(report)
        seal(
            DOCS / "inkplus.json",
            json.dumps(report, separators=(",", ":"), allow_nan=False) + "\n",
        )
    sums = combined(report)
    require(sums == report["combined"], "Combined totals differ")
    for g, v in {
        "new": sums["new"],
        "passes": sums["new_pass"],
        **sums["blocks"],
    }.items():
        print(
            g,
            "sites",
            v["sites"],
            "labelled",
            v["supervised"],
            "positive",
            v["positive"],
        )
        for scope in METRICS:
            print(
                scope,
                {
                    k: round(n["f05"], 5) if n["f05"] is not None else None
                    for k, n in v[scope].items()
                },
            )


if __name__ == "__main__":
    main()
