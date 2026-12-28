"""Recalculate paired summaries from packaged per-site records with the standard library.

Run python3 -I -S -B check_comparison.py in the review package. This checks
reported measurements and cohort membership. It does not run inference.
"""

import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
METHODS = ("base", "weighted", "geometry", "trial", "vc")
OBJECTS = {"PHerc0211", "PHerc0841", "PHerc0800", "PHerc0009B", "PHercParis4"}
STRATA = ("spatial/8-10um", "spatial/2-3um", "large/8-10um", "large/2-3um")
# Independent content seals also catch coordinated edits to rows and totals.
SEALS = {
    "evidence/sites.json": "3b32ab0c58d73f78f2ba6d99dc83df1a5a5a5ec04fcfb5e23ae079b1fecbf4d5",
    "evidence/profiles.json": "091c9df3e9bc48caf7586c954c18f39231ca01ff57f5625b7bb9e8d2a7e7cbde",
    "evidence/spring.json": "910ca07c01a916e2a9e6f928173674fb600f175fa3da8cc00b42e23f552be0cc",
    "evidence/ink.json": "8f60a6e716d8868f459516af820388059cd54d465449886aabb220529c92948f",
    "ct-mend-grid/evidence/metrics.json": "c2ee49c7767145064b38606f6858a420371cb04a332a28df47d626d97b6ac625",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unique(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), "Duplicate JSON key")
    return result


def verify_score(score, nodes):
    sse, peak = score["sse"], score["peak"]
    require(score["n"] == nodes > 0 and peak >= 0, "Node count or peak")
    require(peak**2 <= sse + 1e-9 and sse <= nodes * peak**2 + 1e-9, "SSE bounds")
    for key in ("", "surface_"):
        value = math.sqrt(score[key + "sse"] / nodes)
        require(math.isclose(score[key + "rmse"], value, rel_tol=1e-12), key + "RMSE")
    if "over10" in score:
        require(0 <= score["over10"] <= nodes, "Over-limit count")
        require((score["over10"] > 0) == (peak > 10), "Peak classification")


def pooled(scores):
    n = sum(s["n"] for s in scores)
    return {
        "rmse": math.sqrt(math.fsum(s["sse"] for s in scores) / n),
        "surface": math.sqrt(math.fsum(s["surface_sse"] for s in scores) / n),
        "peak": max(s["peak"] for s in scores),
        "over10_sites": sum(s["peak"] > 10 for s in scores),
    }


def group(rows):
    if not rows:
        return None
    total = {"count": len(rows), "n": sum(r["summary"]["nodes"] for r in rows)}
    for method in METHODS:
        values = [r["scores"][method] for r in rows]
        total[method] = dict(
            pooled(values),
            over10_nodes=sum(s["over10"] for s in values),
            wins_vs_base=sum(r["scores"][method]["sse"] < r["scores"]["base"]["sse"] for r in rows),
        )
    return total


def profiles(plan, data, registered, lines):
    rows = data["rows"]
    require(len(rows) == len(plan["rows"]) == 92, "Expected all 92 attempted sites")
    groups = defaultdict(list)
    for site, row in zip(plan["rows"], rows):
        fields = {k: v for k, v in row.items() if k not in ("summary", "scores")}
        require(site == fields, "Site or coordinates differ from plan")
        panel, name = row["panel"], row["name"]
        groups[f"{panel}/{name}"].append(row)
        stats, scores = row["summary"], row["scores"]
        if panel == "dev":
            old = registered[name]["sites"][site["id"] - 1]
            require(old["id"] == site["id"] and old["nodes"] == stats["nodes"], "Dev site")
            require(old["accepted"] == stats.get("accepted", False), "Dev acceptance")
            for key, method in (("mend", "base"), ("vc", "vc")):
                if key in old:
                    require(old[key] == {k: v for k, v in scores[method].items() if k != "over10"},
                            f"Replayed {key} differs from the registered result")
        else:
            pitch = plan["specs"][name]["micron"]
            require(name in OBJECTS and (pitch == 2.4 or 8 <= pitch < 10), "Specimen or pitch")
            band = "2-3um" if pitch == 2.4 else "8-10um"
            groups[f"{panel}/{band}"].append(row)
            require(stats["nodes"] == (2 * site["radius"] + 1)**2, "Square mask size")
        if "unsupported" in stats:
            require(stats["missing"] and not stats.get("accepted") and set(scores) == {"vc"},
                    "Unsupported CT had an estimate")
        else:
            require(set(scores) == set(METHODS) and not stats["missing"], "Incomplete method set")
            require(stats["accepted"] == (not stats["old_reasons"]), "2.1 decision")
            require(stats["eligible"] == (not stats["reject"]), "Trial decision")
            require(stats["reject"][:len(stats["old_reasons"])] == stats["old_reasons"],
                    "Trial dropped a 2.1 refusal")
        for score in scores.values():
            verify_score(score, stats["nodes"])

    require(set(groups) == set(data["groups"]), "Unexpected summary groups")
    require({r["name"] for r in rows if r["panel"] != "dev"} == OBJECTS, "Wrong specimen set")
    recalculated = {}
    lines.append("Five familiar objects | 2.1 passes before extra holds | RMSE / holes with peak >10 voxels")
    for label, subset in groups.items():
        summary = {
            "attempts": len(subset),
            "vertices": sum(r["summary"]["nodes"] for r in subset),
            "numeric": group([r for r in subset if "base" in r["scores"]]),
            "initial": group([r for r in subset if r["summary"].get("accepted")]),
            "eligible": group([r for r in subset if r["summary"].get("eligible")]),
            "native_complete": sum("vc" in r["scores"] for r in subset),
        }
        require(summary == data["groups"][label], "Wrong pooled scores for " + label)
        recalculated[label] = summary
    for label in STRATA:
        summary = recalculated[label]
        p = summary["initial"]
        columns = "  ".join(f"{m} {p[m]['rmse']:.3f}/{p[m]['over10_sites']}" for m in METHODS)
        lines.append(f"{label}  {p['count']}/{summary['attempts']} holes, {p['n']} nodes, "
                     f"{summary['eligible']['count']} eligible  {columns}")
    return rows


def alerts(elastic):
    require(math.isfinite(elastic["compression"]) and elastic["peak"] >= 0, "Elastic fit")
    warn = not elastic["converged"] or elastic["peak"] > 10
    legacy = warn and elastic["compression"] > 0.01
    require((legacy, warn) == (elastic["legacy_warn"], elastic["warn"]), "Spring decision")
    return legacy, warn


def spring(data, rows, registered, lines):
    passed = {j: r for j, r in enumerate(rows, 1) if r["summary"].get("accepted")}
    require(len(data["masks"]) == len(passed) == 82, "Spring denominator")
    counts = [Counter(), Counter()]
    repeated = {}
    for row in data["masks"]:
        require(row["index"] in passed, "Unexpected or repeated spring fit")
        site = passed.pop(row["index"])
        require(all(site[k] == row[k] for k in ("id", "panel", "name")), "Spring site")
        e, stats = row["elastic"], site["summary"]
        require((e["converged"], e["peak"]) == (stats["elastic_ok"], stats["conflict"]),
                "Spring measurement changed")
        peak = site["scores"]["base"]["peak"]
        require(peak == row["base_peak"], "Spring reference peak")
        for count, flag in zip(counts, alerts(e)):
            count[flag, peak > 10] += 1
        if row["panel"] == "dev":
            repeated[row["name"], row["id"]] = e
    require(not passed, "Missing spring test")
    for label, count in zip(("Legacy", "All fits"), counts):
        lines.append(f"{label} on 82 masked passes including development  "
                     f"TP {count[True, True]}  FP {count[True, False]}  "
                     f"FN {count[False, True]}  TN {count[False, False]}")

    natural = Counter()
    for name, report in data["registered"].items():
        sites = registered[name]["sites"]
        require(len(sites) == report["attempted"] == len(report["rows"]), "Registered attempts")
        if name in ("814", "1447"):
            natural["attempts"] += len(sites)
        old, new = [], []
        for row, site in zip(report["rows"], sites):
            require(all(row[k] == site[k] for k in ("id", "nodes", "accepted")), "Registered gap")
            if not row["accepted"]:
                require(row["elastic"] is None, "Unaccepted fit")
                continue
            i = row["id"]
            legacy, warn = alerts(row["elastic"])
            if name in ("139", "500"):
                require(repeated.pop((name, i)) == row["elastic"], "Development fit mismatch")
            else:
                natural.update({"passes": 1, "legacy": legacy, "new": warn})
            if legacy:
                old.append(i)
            if warn:
                new.append(i)
        require(old == report["legacy_warn_ids"] and new == report["warn_ids"]
                and sorted(set(new) - set(old)) == report["additional_ids"], "Warning IDs")
    require(not repeated, "Unmatched development fits")
    lines.append(f"Natural gaps  {natural['passes']}/{natural['attempts']} passed, alerts {natural['legacy']} -> "
                 f"{natural['new']}. No hidden reference.")


def ink(data, lines):
    rows = data["sites"]
    require([r["id"] for r in rows] == list(range(1, 10)), "Expected nine ink masks")
    for r in rows:
        n, a, b = r["pixels"], r["base_flips"], r["trial_flips"]
        require(0 <= r["restored"] <= a <= n and 0 <= r["introduced"] <= n - a,
                "Impossible flip counts")
        require(b == a - r["restored"] + r["introduced"], "Per-mask flip balance")
    total = {k: sum(r[k] for r in rows)
             for k in ("pixels", "base_flips", "trial_flips", "restored", "introduced")}
    require(all(data["core"][k] == v for k, v in total.items()), "Ink pixel totals")
    for key in ("base_mae", "trial_mae"):
        mae = math.fsum(r["pixels"] * r[key] for r in rows) / total["pixels"]
        require(math.isclose(mae, data["core"][key], rel_tol=1e-12), "Weighted score MAE")
        total[key] = mae
    changes = [r["trial_flips"] - r["base_flips"] for r in rows]
    lines.append(f"139 detector | 9 masks, {total['pixels']} pixels  "
                 f"flips {total['base_flips']} -> {total['trial_flips']}  "
                 f"restored {total['restored']}, introduced {total['introduced']}")
    lines.append(f"MAE {total['base_mae']:.8f} -> {total['trial_mae']:.8f}  "
                 f"fewer/tied/more flips {sum(x < 0 for x in changes)}/{changes.count(0)}/"
                 f"{sum(x > 0 for x in changes)}  excluding mask 6 delta {sum(changes)-changes[5]:+d}")


def comparison(rows, registered, lines):
    candidates = {r["id"]: r["scores"] for r in rows if r["name"] == "500"}
    common = []
    for site in registered["500"]["sites"]:
        status = site["gapfill_status"]
        require(status["id"] == site["id"] and status["numeric"] == ("gapfill" in site),
                "Gapfill availability")
        require(status["accepted"] == (status["numeric"] and site["id"] != 5),
                "Gapfill #05 must be included as declined")
        if status["numeric"] and "mend" in site:
            verify_score(site["gapfill"], site["nodes"])
            common.append(dict(candidates[site["id"]], gapfill=site["gapfill"]))
    n = sum(r["base"]["n"] for r in common)
    require((len(common), n) == (11, 747), "500P2 comparison denominator")
    lines.append("500P2 development | 11 numerical results, 747 nodes, including declined Gapfill #05")
    for method in ("base", "trial", "gapfill", "vc"):
        stats = pooled([r[method] for r in common])
        lines.append(f"  {method:<8} XYZ {stats['rmse']:.3f}  surface {stats['surface']:.3f}  "
                     f"peak {stats['peak']:.3f}  holes >10 {stats['over10_sites']}")


def main():
    docs = {}
    for name in SEALS:
        docs[name] = json.loads((ROOT / name).read_text(encoding="utf-8"), object_pairs_hook=unique)
    registered = docs["ct-mend-grid/evidence/metrics.json"]
    lines = []
    rows = profiles(docs["evidence/sites.json"], docs["evidence/profiles.json"], registered, lines)
    spring(docs["evidence/spring.json"], rows, registered, lines)
    ink(docs["evidence/ink.json"], lines)
    comparison(rows, registered, lines)
    for name, digest in SEALS.items():
        payload = json.dumps(docs[name], sort_keys=True, separators=(",", ":"), allow_nan=False)
        require(hashlib.sha256(payload.encode()).hexdigest() == digest, "Changed evidence " + name)
    print("\n".join(lines))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, LookupError, TypeError, ArithmeticError, OSError) as exc:
        sys.exit(f"Comparison check failed: {exc}")
