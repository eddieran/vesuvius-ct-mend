"""Audit the sealed texture statistics. Run python3 -I -B -S check_texture.py."""

import hashlib
import json
import math
import sys
from pathlib import Path

SHA256 = "6d61cb027f1bedcbbe00f97ecbe20f1c031cca7611b7c8258b38b17d2751131d"
SUMS = ("dot", "ref_energy", "energy", "sse")
SCORES = ("D", "energy_ratio", "rmse")
METHODS = ("mend", "gapfill", "vc", "prior", "self", "minus4", "plus4")
COUNTS = ("detector_pixels", "nearest_pixels", "support_pixels", "pixels")
REVISIONS = {
    "legacy": ("ink-bridge-139", [253200, 253200, 150900, 111144]),
    "t2": ("ink-bridge-centered", [265814, 265568, 158164, 117395]),
}


def require(ok, where):
    if not ok:
        raise ValueError(f"Mismatch at {where}")


def check(actual, expected, path):
    """Use tolerances only for floating point measurements."""
    require(type(actual) is type(expected), path)
    if isinstance(expected, dict):
        require(actual.keys() == expected.keys(), path + " keys")
        for key, value in expected.items():
            check(actual[key], value, f"{path}.{key}")
    elif isinstance(expected, list):
        require(len(actual) == len(expected), path + " length")
        for i, value in enumerate(expected):
            check(actual[i], value, f"{path}[{i}]")
    elif isinstance(expected, float):
        require(math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12), path)
    else:
        require(actual == expected, path)


def metrics(pixels, dot, ref_energy, energy, sse):
    return dict(pixels=pixels, dot=dot, ref_energy=ref_energy, energy=energy, sse=sse,
                D=2 * dot / (ref_energy + energy), energy_ratio=energy / ref_energy,
                rmse=math.sqrt(sse / pixels))


def mean(values):
    return math.fsum(values) / len(values)


def sensitivity(values):
    reduced = [mean(values[:i] + values[i + 1:]) for i in range(len(values))]
    return [min(reduced), max(reduced)]


def summarize(rows, domain, reference, name):
    require(len(rows) == len(domain), name + " site count")
    sites = []
    for i, (row, hole) in enumerate(zip(rows, domain), 1):
        path = f"{name} hole {i}"
        n = hole["pixels"]
        raw = [row[k] for k in SUMS]
        require(all(type(x) is float and math.isfinite(x) for x in raw), path)
        dot, ref, energy, sse = raw
        require(ref == reference[i - 1]["ref_energy"] > 0 and energy >= 0, path)
        require(abs(dot) <= math.sqrt(ref * energy) * (1 + 1e-12), path)
        require(0 <= sse <= n * 255**2 and (16 * sse).is_integer(), path)
        if name == "self":
            require(dot == ref == energy and sse == 0, path)
        sites.append(dict(id=i, **metrics(n, *raw)))
    n = sum(r["pixels"] for r in sites)
    pooled = metrics(n, *(math.fsum(r[k] for r in sites) for k in SUMS))
    values = {k: [r[k] for r in sites] for k in SCORES}
    return dict(sites=sites, pooled=pooled,
                mean={k: mean(v) for k, v in values.items()},
                loo_range={k: sensitivity(v) for k, v in values.items()})


def compare(mend, other):
    # Positive differences favor CT Mend on both scales.
    result = {}
    for key, sign in (("D", 1), ("rmse", -1)):
        differences = [sign * (a[key] - b[key]) for a, b in zip(mend, other)]
        indexed = list(enumerate(differences, 1))
        result[key] = dict(wins=[i for i, d in indexed if d > 0],
                           ties=[i for i, d in indexed if d == 0],
                           losses=[i for i, d in indexed if d < 0], undefined=[],
                           mean=mean(differences), loo_range=sensitivity(differences))
    return result


def audit(report):
    check(report["reference_layers"], [12, 16], "reference layers")
    check(report["control_starts"], dict(self=12, minus4=8, plus4=16), "controls")
    check(report["wins_reference"], "mend", "paired method")
    results = {}
    for revision, (archive, counts) in REVISIONS.items():
        panel = report[revision]
        check(panel["archive"], archive, revision)
        domain = panel["domain"]
        check([domain[k] for k in COUNTS], counts, revision + " domain")
        holes = domain["sites"]
        check([h["id"] for h in holes], list(range(1, 10)), revision + " IDs")
        require(all(type(h["pixels"]) is int and h["pixels"] > 0 for h in holes),
                revision + " pixels")
        check(sum(h["pixels"] for h in holes), counts[-1], revision + " coverage")
        data = panel["methods"]
        names = METHODS + (("trial",) if revision == "t2" else ())
        require(data.keys() == set(names), revision + " methods")
        reference = data["self"]["sites"]
        require(len(reference) == len(holes), revision + " self control")
        methods = {k: summarize(data[k]["sites"], holes, reference, k) for k in names}
        check(data, methods, revision + ".methods")
        pairs = {k: compare(methods["mend"]["sites"], methods[k]["sites"])
                 for k in names if k != "mend"}
        check(panel["wins"], pairs, revision + ".wins")
        results[revision] = methods, pairs
    return results


def main():
    raw = (Path(__file__).resolve().parent / "evidence" / "texture.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == SHA256, "evidence/texture.json SHA-256")
    results = audit(json.loads(raw))
    print("PASS  PHerc. 139 w035 | legacy and T2 | same nine masked development holes")
    print("Checked the file seal and arithmetic only. No CT images or stacks reprocessed.")
    print("D measures directional texture agreement. Fiber identity and text remain unverified.")
    methods, pairs = results["t2"]
    print(f"\nT2 | {methods['mend']['pooled']['pixels']:,} interior pixels | layers [12, 16)")
    print("Method          Mean D  Mean RMSE  Mean energy ratio  Pooled D  Pooled RMSE")
    for key, result in methods.items():
        label = {"mend": "CT Mend 2.1", "gapfill": "Gapfill", "vc": "VC3D"}.get(key, key)
        avg, pool = result["mean"], result["pooled"]
        print(f"{label:14} {avg['D']:7.3f} {avg['rmse']:10.3f} {avg['energy_ratio']:18.3f}"
              f" {pool['D']:9.5f} {pool['rmse']:12.3f}")
    print("\nPaired wins/ties/losses for CT Mend 2.1. Positive differences favor 2.1.")
    print("Ranges measure leave-one-hole-out sensitivity. No confidence intervals inferred.")
    for key in ("gapfill", "vc", "trial"):
        for metric, pair in pairs[key].items():
            counts = "/".join(str(len(pair[k])) for k in ("wins", "ties", "losses"))
            low, high = pair["loo_range"]
            print(f"vs {key:7} {metric:4}  {counts}  mean {pair['mean']:+.3f}"
                  f"  range [{low:+.3f}, {high:+.3f}]  losses {pair['losses']}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, ArithmeticError) as error:
        sys.exit(f"Texture check failed. {error}")
