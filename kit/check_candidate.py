"""Recheck the private review copy using only Python's standard library."""

import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
METHODS = ("base", "arc", "gapfill", "vc")


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def verify_files():
    found = set()
    for line in (ROOT / "CANDIDATE.sha256").read_text().splitlines():
        digest, name = line.split("  ", 1)
        path = ROOT / name
        check(
            name not in found
            and path.resolve().is_relative_to(ROOT)
            and not path.is_symlink(),
            name,
        )
        check(hashlib.sha256(path.read_bytes()).hexdigest() == digest, name)
        found.add(name)
    check(len(found) == 212, "Unexpected manifest length")


def pooled(rows, m):
    return math.sqrt(
        math.fsum(r["methods"][m]["sse"] for r in rows) / sum(r["nodes"] for r in rows)
    )


def verify_results(rows):
    check([r["id"] for r in rows] == list(range(1, 49)), "Expected 48 holes")
    check(
        len({(r["mesh"], r["shape"], r["target"]) for r in rows}) == 48,
        "Duplicate design",
    )
    for r in rows:
        for m in METHODS:
            v = r["methods"][m]
            check(
                v["numeric"] is True and type(v["accepted"]) is bool, "Missing estimate"
            )
            check(
                0 <= v["rmse"] <= v["peak"] + 1e-9
                and math.isclose(pooled([r], m), v["rmse"], rel_tol=1e-10),
                "Per-hole error",
            )
        check(
            r["methods"]["base"]["accepted"] == r["methods"]["arc"]["accepted"],
            "Coverage changed",
        )
    for label, n, accepted in (
        ("small", 768, [32, 32, 31, 32]),
        ("large", 1552, [9, 9, 11, 16]),
    ):
        part = [r for r in rows if r["group"] == label]
        check(sum(r["nodes"] for r in part) == n, "Vertex count")
        counts = [sum(r["methods"][m]["accepted"] for r in part) for m in METHODS]
        check(counts == accepted, "Coverage")
        print(label, len(part), "holes, accepted or filled", counts)
    small = [r for r in rows if r["group"] == "small"]
    common = [r for r in small if all(r["methods"][m]["accepted"] for m in METHODS)]
    check(
        len(common) == 31
        and sum(r["nodes"] for r in common) == 731
        and [r["id"] for r in small if r not in common] == [36],
        "Intersection",
    )
    print("RMSE in um", *METHODS)
    for name, part, expected in (
        ("common", common, [15.456, 15.921, 19.174, 25.818]),
        ("all small", small, [21.724, 20.897, 25.806, 27.001]),
        ("all holes", rows, [29.469, 29.226, 37.798, 65.928]),
    ):
        scores = [round(pooled(part, m), 3) for m in METHODS]
        check(scores == expected, "Pooled " + name)
        print(name, scores)
    for m, expected in (("gapfill", 27), ("vc", 26)):
        wins = sum(r["methods"]["base"]["sse"] < r["methods"][m]["sse"] for r in common)
        check(wins == expected, "Per-hole wins")
        print("Base wins against", m, wins, "of", len(common))
    check([r["id"] for r in rows if r["alert"]] == [2, 25, 36], "Warnings")
    worst = max(
        (r for r in rows if r["methods"]["base"]["accepted"]),
        key=lambda r: r["methods"]["base"]["peak"],
    )
    check(
        worst["id"] == 36 and round(worst["methods"]["base"]["peak"], 3) == 199.662,
        "Peak error",
    )
    print("Largest accepted CT Mend peak, hole 36, 199.662 um")


if __name__ == "__main__":
    verify_files()
    verify_results(json.loads((ROOT / "holdout.json").read_bytes()))
    for test in ("windows", "entry", "matched", "texture", "comparison"):
        subprocess.run(
            [sys.executable, "-I", "-B", "-S", "check_" + test + ".py"],
            cwd=ROOT / "ct-mend-surfaces",
            check=True,
        )
