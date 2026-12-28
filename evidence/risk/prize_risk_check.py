"""Standalone coverage and failure arithmetic. Input contains scalar records only."""

import argparse
import json
import math
from pathlib import Path

TARGETS = {"profile": 92, "arc": 48, "third": 48}


def require(flag):
    if not flag:
        raise ValueError("Invalid coverage record")


def flag(d):
    n = d["peak"]
    require(n is None or (math.isfinite(n) and n >= 0))
    require(d["hold"] is (n is None or n > 20))
    return d["hold"]


def summarize(rows):
    passed = [r for r in rows if r["accepted"]]
    for r in passed:
        spring = not r["converged"] or r["elastic"] > 10
        require(math.isfinite(r["elastic"]) and r["elastic"] >= 0 and r["spring_hold"] is spring)
        for k in ("strict_directional", "directional"):
            flag(r[k])
        require(r["hold"] is (spring or r["directional"]["hold"]))
        require(r["strict_hold"] is (spring or r["strict_directional"]["hold"]))
        require(r["limit_um"] > 0 and type(r["nodes"]) is int and r["nodes"] > 0)
        require(r["review_only"] is
                (r["hold"] and r["converged"] and r["directional"]["peak"] is not None))
        for k in ("base", "alternative", "strict_alternative"):
            a = r[k]
            peak, sse = a["peak_um"], a["sse_um2"]
            require(math.isfinite(peak) and math.isfinite(sse) and peak >= 0)
            require(peak**2 - 1e-6 <= sse <= r["nodes"]*peak**2 + 1e-6)
            require((peak > r["limit_um"]) == (a["over"] > 0))
            require(0 <= a["over"] <= r["nodes"])
        require(r["review_only"] or r["base"] == r["alternative"])

    def measure(selected, k="base"):
        points = sum(s["nodes"] for s in selected)
        return {"gaps": len(selected), "nodes": points,
                "failures": sum(s[k]["over"] > 0 for s in selected),
                "peak_um": max((s[k]["peak_um"] for s in selected), default=None),
                "rmse_um": math.sqrt(math.fsum(s[k]["sse_um2"] for s in selected) / points)
                if points else None}

    def gate(key):
        held = [r for r in passed if r[key]]
        keep = [r for r in passed if not r[key]]
        return {"held": len(held), "caught": sum(r["base"]["over"] > 0 for r in held),
                "retained": measure(keep)}

    return {"attempts": len(rows), "accepted": measure(passed),
            "spring": gate("spring_hold"), "strict": gate("strict_hold"), "linked": gate("hold"),
            "strict_diagnostic": measure(passed, "strict_alternative"),
            "linked_diagnostic": measure(passed, "alternative")}


def totals(rows):
    require([(r["batch"], r["index"]) for r in rows] ==
            [(name, i+1) for name, n in TARGETS.items() for i in range(n)])
    require(all(type(r["accepted"]) is bool for r in rows))
    return {name: summarize([r for r in rows if name == "all" or name == r["batch"]])
            for name in ["all", *TARGETS]}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("file", type=Path)
    data = json.loads(cli.parse_args().file.read_bytes())
    result = totals(data["rows"])
    require(data["summary"] == result)
    for name, v in result.items():
        print(name, v["attempts"], "attempts", v["accepted"]["gaps"], "passes")
        for k in ("spring", "strict", "linked"):
            print(k, v[k]["held"], "held", v[k]["caught"], "large errors caught")
