"""Recompute coverage, matched errors and per-site wins from the review packet."""

import json
import math
from pathlib import Path

NAMES = ("base", "gapfill", "vc")
KEYS = ("spatial/8-10um", "spatial/2-3um", "large/8-10um", "large/2-3um")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def pool(rows, name):
    if not rows:
        return None
    shots = [r[name] for r in rows]
    n = sum(r["nodes"] for r in rows)
    sse = math.fsum(s["sse"] for s in shots)
    return {
        "count": len(rows),
        "nodes": n,
        "rmse": math.sqrt(sse / n),
        "peak": max(s["peak"] for s in shots),
        "over10_sites": sum(s["peak"] > 10 for s in shots),
        "over10_nodes": sum(s["over10"] for s in shots),
    }


def paired(rows):
    result = {m: pool(rows, m) for m in NAMES}
    result["indices"] = [r["index"] for r in rows]
    for m in NAMES[1:]:
        diff = [r["base"]["sse"] - r[m]["sse"] for r in rows]
        result["base_vs_" + m] = {
            "wins": sum(d < 0 for d in diff),
            "ties": sum(d == 0 for d in diff),
            "losses": sum(d > 0 for d in diff),
        }
    return result


def summary(rows):
    result = {"attempts": len(rows), "vertices": sum(r["nodes"] for r in rows)}
    for label in ("accepted", "numeric"):
        cohorts = {m: [r for r in rows if r[m][label]] for m in NAMES}
        result[label] = {
            "own": {m: pool(cohorts[m], m) for m in NAMES},
            "common": paired([r for r in rows if all(r[m][label] for m in NAMES)]),
        }
    return result


def groups(rows):
    strata = {k: summary([r for r in rows if r["stratum"] == k]) for k in KEYS}
    units = sorted({r["panel"] + "/" + r["name"] for r in rows})
    strata.update(
        {
            k: summary([r for r in rows if r["panel"] + "/" + r["name"] == k])
            for k in units
        }
    )
    return strata


def validate(m, n):
    require(type(m["numeric"]) is bool and type(m["accepted"]) is bool, "Flags")
    require(
        isinstance(m["reason"], str) and bool(m["reason"]) != m["accepted"], "Reason"
    )
    if not m["numeric"]:
        require(
            set(m) == {"accepted", "numeric", "reason"} and not m["accepted"],
            "No estimate",
        )
        return
    sse, peak, out = m["sse"], m["peak"], m["over10"]
    require(
        math.isfinite(sse)
        and peak >= 0
        and peak**2 <= sse + 1e-9
        and sse <= n * peak**2 + 1e-9,
        "Score bounds",
    )
    require(
        type(out) is int and 0 <= out <= n and (peak > 10) == (out > 0),
        "Over-limit count",
    )
    require(math.isclose(m["rmse"], math.sqrt(sse / n), rel_tol=1e-12), "RMSE")


def review(record, historical, plan):
    rows = record["rows"]
    require(len(rows) == 69 and len(historical) == len(plan["rows"]) == 92, "Count")
    for j, r in enumerate(rows, 24):
        x = historical[j - 1]
        s = plan["rows"][j - 1]
        spacing = plan["specs"][s["name"]]["micron"]
        scale = "2-3um" if 2 <= spacing < 3 else "8-10um"
        require(
            r["index"] == j
            and all(r[k] == x[k] == s[k] for k in ("id", "name", "panel")),
            "Order",
        )
        require(
            r["stratum"] == s["panel"] + "/" + scale and r["stratum"] in KEYS, "Stratum"
        )
        require(
            r["nodes"] == x["summary"]["nodes"] == (2 * s["radius"] + 1) ** 2, "Mask"
        )
        for name in NAMES:
            m = r[name]
            validate(m, r["nodes"])
            if name != "gapfill":
                require(
                    m["numeric"]
                    and m["accepted"] == (name == "vc" or x["summary"]["accepted"]),
                    "Decision",
                )
                ref = x["scores"][name]
                require(
                    all(m[k] == ref[k] for k in ("sse", "peak", "over10", "rmse")),
                    "Previous score",
                )
    require(record["groups"] == groups(rows), "Summary changed")
    return rows


def main():
    root = Path(__file__).resolve().parent / "evidence"

    def get(name):
        return json.loads((root / name).read_text())

    rows = review(get("matched.json"), get("profiles.json")["rows"], get("sites.json"))
    print("Recorded XYZ measurements, native voxels. CT Mend / Gapfill / VC3D")
    for key, cohort in groups(rows).items():
        if key in KEYS:
            for tag in ("accepted", "numeric"):
                joint = cohort[tag]["common"]
                passed = [(cohort[tag]["own"][m] or {}).get("count", 0) for m in NAMES]
                vals = (
                    [round(joint[m]["rmse"], 3) for m in NAMES]
                    if joint["indices"]
                    else None
                )
                print(
                    key,
                    tag,
                    "own",
                    passed,
                    "joint",
                    len(joint["indices"]),
                    "RMSE",
                    vals,
                )
    print("69 sites checked. Summary audit only. No CT or model run.")


if __name__ == "__main__":
    main()
