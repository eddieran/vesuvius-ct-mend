"""Standard-library numerical and file checks for the combined private copy."""

import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def check(ok, note):
    if not ok:
        raise ValueError(note)


def files():
    seen = set()
    for line in (ROOT / "REVIEW.sha256").read_text().splitlines():
        h, key = line.split("  ", 1)
        p = ROOT / key
        check(
            key not in seen and not p.is_symlink() and p.resolve().is_relative_to(ROOT),
            key,
        )
        check(hashlib.sha256(p.read_bytes()).hexdigest() == h, key)
        seen.add(key)
    check(len(seen) == 201, "file count")


def score(tp, fp, fn, tn):
    d = 5 * tp + 4 * fp + fn
    return 5 * tp / d if d else None


def totals(rows):
    return [sum(r[k] for r in rows) for k in ("tp", "fp", "fn", "tn")]


def masked(data):
    rows = data["rows"]
    check(sorted(r["id"] for r in rows) == list(range(1, 25)), "site IDs")
    check(all(r["pixels"] == 10000 and r["side"] == 5 for r in rows), "mask")
    for mode, targets in (
        ("single", [25038, 24399, 26187, 21858]),
        ("blend", [20716, 18481, 20150, 18160]),
    ):
        group = data[mode]["all"]
        for m, expected in zip(("base", "arc", "gapfill", "vc"), targets, strict=True):
            items = [
                (r if mode == "single" else r["context"])["methods"][m] for r in rows
            ]
            check(
                all(a["extra"] + a["lost"] == a["flips"] for a in items), "directions"
            )
            check(
                sum(a["flips"] for a in items)
                == expected
                == group["methods"][m]["flips"],
                m,
            )
            rmse = math.sqrt(sum(a["rmse"] ** 2 for a in items) / len(items))
            check(math.isclose(rmse, group["methods"][m]["rmse"], rel_tol=1e-6), m)
        marked = [r["supervised"] for r in rows if r["supervised"]]
        check(
            len(marked) == 2 and sum(bool(x["positive"]) for x in marked) == 1,
            "support",
        )
        counts = totals([v[mode]["ref"] for v in marked])
        check(sum(counts) == 4741 and counts[0] + counts[2] == 1398, "supervision")
        check(counts[0] == (3 if mode == "single" else 1250), "hits")
        print("24 windows", mode, "changed pixels", targets, "of 240000 per method")


def interior(data):
    windows = data["windows"]
    check([w["id"] for w in windows] == list(range(1, 37)), "window IDs")
    for m in ("intact", "mend", "gapfill", "vc"):
        check(all(w["reference"][m]["blend"]["different"] == 0 for w in windows), m)
        for area in ("supervised", "holes"):
            region = data["regions"][area]
            for mode in ("single", "blend"):
                items = [w["regions"][area]["methods"][m][mode] for w in windows]
                counts = totals(items)
                agg = region["methods"][m][mode]
                check(counts == totals([agg]) and sum(counts) == region["pixels"], m)
                check(math.isclose(score(*counts), agg["f05"]), m)
    marked = [w["regions"]["supervised"] for w in windows]
    check(
        [i + 1 for i, r in enumerate(marked) if r["positive"]] == [1, 2, 7, 8],
        "positive tiles",
    )
    for area in ("supervised", "holes"):
        change = []
        for omit in (None, 2):
            keep = [
                w["regions"][area]["methods"]["intact"]
                for w in windows
                if w["id"] != omit
            ]
            a, b = [score(*totals([r[k] for r in keep])) for k in ("single", "blend")]
            change.append(b - a)
        print("36 windows", area, "intact delta F0.5, all and excluding #2", *change)
        check(change[0] > 0.03 and abs(change[1]) < 0.003, "sensitivity")


if __name__ == "__main__":
    files()
    masked(json.loads((ROOT / "window-24.json").read_text()))
    interior(json.loads((ROOT / "window-36.json").read_text()))
    print("201 files verified. Numerical checks passed.")
