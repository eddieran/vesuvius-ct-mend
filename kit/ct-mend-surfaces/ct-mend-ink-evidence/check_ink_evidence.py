"""Offline checks on published counts and digests only. No scan or model required."""

import argparse
import hashlib
import json
import math
from pathlib import Path

ARCHIVE = "outputs/ct-mend-sampling/ct-mend-sampling-review.zip"
SOLVER = "08c2f053def997a566303ffd649cc8d8e8de20db174af694936d980355969b90"
LOCKS = {
    "139": "cfd9d0c4cf4793b57ad58d3b77cc87906e0b904a7bc0003e90eb456db3bd67b9",
    "t2": "0a819d703a35b966abb32b861cf6e00f64df92253ceba0017d403cbc9e8982b9",
    "centered": "23b753f3d663dc32b163e427b88aa4214150060c5ceb52d672479e69db761ab8",
}
W043 = "4505e6dc2e6ecd1b366dda11f45db3a4c3c47f9b81c87ba10219df1825b43ef3"
METHODS = ("mend", "vc", "gapfill", "prior")
TILE = 28 * 128**2


def require(ok, name):
    if not ok:
        raise ValueError("Mismatch in " + name)


def sums(path):
    records = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        h, name = line.split("  ", 1)
        require(name and name not in records and len(h) == 64, "manifest")
        records[name] = h
    return records


def verify_files(root):
    root = root.resolve()
    table = root / "SHA256SUMS"
    require(not table.is_symlink(), "checksum file")
    records = sums(table)
    for name, h in records.items():
        p = root / name
        require(
            p.resolve().is_relative_to(root)
            and p.resolve() == p
            and p.relative_to(root).as_posix() == name
            and p.is_file(),
            name,
        )
        require(hashlib.sha256(p.read_bytes()).hexdigest() == h, name)
    require(records[ARCHIVE] == SOLVER, "frozen solver")
    return records


def labels(region, old):
    n = region["supervised"]
    require((n is not None) == old, "supervision availability")
    positives = set()
    for m in region["methods"].values():
        c = m["supervision"]
        if not old:
            require(c is None, "T2 labels")
            continue
        t, f, miss, neg = (c[k] for k in ("tp", "fp", "fn", "tn"))
        require(
            min(t, f, miss, neg) >= 0 and t + f + miss + neg == n <= region["pixels"],
            "counts",
        )
        positives.add(t + miss)
        for k, a, b in (
            ("precision", t, t + f),
            ("recall", t, t + miss),
            ("f05", 5 * t, 5 * t + 4 * f + miss),
        ):
            require(c[k] == (a / b if b else None), k)
    require(len(positives) == int(old), "truth counts")


def batch(data, key):
    old = key == "139"
    sites, ctrl = data["sites"], data["control"]
    common = data["subsets"]["common"]
    require(data["revision"] == (1 if old else 2) and ctrl["t2"] == (not old), key)
    require(
        [s["index"] for s in sites] == common["indices"] == list(range(9))
        and all(all(s["allow"][m] for m in METHODS) for s in sites)
        and len(data["subsets"]) == 9
        and all(s == common for s in data["subsets"].values()),
        "cohort",
    )
    for m in METHODS:
        rows = [s["geometry"][m] for s in sites]
        total = common["geometry"][m]
        require(
            sum(r["n"] for r in rows) == total["n"] == 633
            and all(r["n"] == s["nodes"] for r, s in zip(rows, sites)),
            m,
        )
        for prefix in ("", "surface_"):
            error, score = prefix + "sse", prefix + "rmse"
            for r in rows:
                require(
                    math.isclose(r[score] ** 2 * r["n"], r[error], rel_tol=1e-12), score
                )
            require(
                math.isclose(
                    total[score] ** 2 * 633, sum(r[error] for r in rows), rel_tol=1e-12
                ),
                error,
            )
        require(
            total["peak"] == max(r["peak"] for r in rows)
            and total["over10"] == [i for i, r in enumerate(rows) if r["peak"] > 10],
            "peak",
        )
    regions = [r["ink"] for r in sites]
    pool, full = common["ink"], data["full_roi"]
    for r in regions + [pool, full]:
        labels(r, old)
        require(set(r["methods"]) == {*METHODS, "intact", "archive"}, "methods")
        if key != "t2":
            require(
                all(v["vs_intact"] == v["vs_archive"] for v in r["methods"].values()),
                "archive",
            )
    require(
        sum(r["pixels"] for r in regions)
        == pool["pixels"]
        == (253200 if old else 265814),
        "pixels",
    )
    require(
        full["pixels"] == 1024**2
        and ctrl["voxel_count"] == 64 * TILE
        and full["methods"]["archive"]["vs_intact"]
        == {"flips": ctrl["flips"], "mae": ctrl["score_mae"]}
        and ctrl["arrays_equal"] == (key != "t2"),
        "control",
    )
    flips = []
    for m, total in pool["methods"].items():
        rows = [r["methods"][m] for r in regions]
        for ref in ("vs_intact", "vs_archive"):
            require(sum(r[ref]["flips"] for r in rows) == total[ref]["flips"], "flips")
            mae = (
                sum(r[ref]["mae"] * s["pixels"] for r, s in zip(rows, regions))
                / pool["pixels"]
            )
            require(math.isclose(mae, total[ref]["mae"], abs_tol=1e-12), "MAE")
        if old:
            for k in ("tp", "fp", "fn", "tn"):
                require(
                    sum(r["supervision"][k] for r in rows) == total["supervision"][k], k
                )
    flips = [pool["methods"][m]["vs_intact"]["flips"] for m in METHODS]
    expected = {
        "139": [16194, 32234, 20807, 17993],
        "t2": [19000, 34240, 26684, 20130],
        "centered": [17223, 35852, 27359, 22329],
    }
    require(flips == expected[key], key)
    return flips


def holdout(data):
    rows = data["sites"]
    require(len({(s["x"], s["y"]) for s in rows}) == len(rows) == 12, "w043 tiles")
    for k, count in (("half", 4272293), ("centered", 0)):
        items = [s[k] for s in rows]
        v = data["summary"][k]
        require(
            all(x["n"] == TILE and x["mae"] == x["sum_abs"] / TILE for x in items), k
        )
        require(
            all(sum(x[f] for x in items) == v[f] for f in ("n", "different", "sum_abs"))
            and v["peak"] == max(x["peak"] for x in items)
            and v["different"] == count
            and v["fraction"] == count / v["n"]
            and v["mae"] == v["sum_abs"] / v["n"],
            k,
        )


def check(root):
    files = verify_files(root)
    data, seals = {}, {}
    for k, lock in LOCKS.items():
        path = f"evidence/ink-bridge-{k}/"
        require(files[path + "manifest.sha256"] == lock, k)
        seals[k] = sums(root / path / "manifest.sha256")
        for name in ["metrics.json", "control.sha256", "predictions.sha256"] + (
            ["centering.json"] if k == "centered" else []
        ):
            require(files[path + name] == seals[k]["reports/" + name], name)
        d = data[k] = json.loads((root / path / "metrics.json").read_bytes())
        require(
            d["control"]["prediction_seal"] == files[path + "predictions.sha256"], k
        )
        print(k, "flips vs intact", *batch(d, k))
    a, b = seals["t2"], seals["centered"]
    for n in (
        "predictions/geometry.npz",
        "predictions/decisions.json",
        "predictions/geometry.sha256",
        "predictions/runtime.json",
        "control/archive-scores.npy",
    ):
        require(a[n] == b[n], n)
    require(
        a["control/archive-scores.npy"] == b["control/intact-scores.npy"],
        "archive scores",
    )
    for x, y in zip(data["t2"]["sites"], data["centered"]["sites"]):
        require(
            {k: v for k, v in x.items() if k != "ink"}
            == {k: v for k, v in y.items() if k != "ink"},
            "geometry",
        )
    c = json.loads((root / "evidence/ink-bridge-centered/centering.json").read_bytes())
    require(
        c["source"] == LOCKS["t2"]
        and c["exact_scores_vs_previous_archive"]
        and c["geometry"] == a["predictions/geometry.npz"]
        and c["renderer"] == b["reports/renderer.sha256"]
        and c["original"] == data["t2"]["control"]
        and c["centered"] == data["centered"]["control"],
        "centering",
    )
    for k, n in (("calibration", 4), ("remaining", 60)):
        r = c["tiles"][k]
        require(
            r["tiles"] == r["exact_after"] == n
            and r["voxels"] == n * TILE
            and r["after"] == 0,
            k,
        )
    require(
        sum(r["before"] for r in c["tiles"].values())
        == c["original"]["changed"]
        == 21188210
        and c["centered"]["changed"] == 0,
        "tile totals",
    )
    path = "evidence/w043/metrics.json"
    require(files[path] == W043, path)
    holdout(json.loads((root / path).read_bytes()))
    print(
        "OK",
        len(files),
        "files, 3 x 9 holes, W035 64 tiles, W043 12 tiles. Summary checks only.",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "root", type=Path, nargs="?", default=Path(__file__).resolve().parent
    )
    check(cli.parse_args().root)
