"""Measure ink pixels and unbroken straight runs after a surface intervention.

Public arithmetic check (standard library only): python3 prize_ink.py --check ink.json
The default action uses the private research workspace and its local data caches.
"""

import argparse
import json
from pathlib import Path

MODELS = ("mend", "gapfill", "vc", "zero", "median", "intact")
SCOPES = ("pixels", "runs21")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def metrics(c):
    """TP, FP, FN, TN. Undefined ratios stay null."""
    require(len(c) == 4 and all(type(v) is int and v >= 0 for v in c), "Bad counts")
    t, f, missing, _ = c
    d = 5*t + 4*f + missing
    return {"counts": c, "f05": 5*t / d if d else None,
            "recall": t / (t + missing) if t + missing else None,
            "precision": t / (t + f) if t + f else None}


def continuous(mask, axis, span=21):
    """One result per legal starting point. No wrapping or unknown pixels."""
    import numpy as np

    require(mask.ndim == 2 and mask.dtype == bool and axis in (0, 1)
            and 0 < span <= mask.shape[axis], "Invalid segment")
    a = np.moveaxis(mask, axis, 0)
    s = np.empty((a.shape[0]+1, a.shape[1]), dtype=np.int32)
    s[0] = 0
    a.cumsum(axis=0, out=s[1:])
    return s[span:] - s[:-span] == span


def measure(label, valid, pred):
    """For a run, include only full supervision and test equality to all positives."""
    import numpy as np

    require(set(pred) == set(MODELS) and label.ndim == 2 and all(
        a.shape == label.shape and a.dtype == bool for a in (valid, label, *pred.values())
    ), "Expected matched boolean maps")

    def samples(a, scope):
        if scope == "pixels":
            return a[valid]
        return np.concatenate([continuous(a, ax)[continuous(valid, ax)] for ax in (0, 1)])

    row = {}
    for scope in SCOPES:
        y = samples(label, scope)
        row[scope] = {}
        for k, x in pred.items():
            p = samples(x, scope)
            t, f = int(p[y].sum()), int(p[~y].sum())
            row[scope][k] = [t, f, int(y.sum())-t, int((~y).sum())-f]
    return row


def pool(rows):
    result = {}
    for scope in SCOPES:
        totals = {m: [0]*4 for m in MODELS}
        for row in rows:
            values = row[scope]
            require(set(values) == set(MODELS), "Missing method")
            for m, counts in values.items():
                metrics(counts)
                totals[m] = [a+b for a, b in zip(totals[m], counts, strict=True)]
            require(len({(t+fn, f+tn) for t, f, fn, tn in values.values()}) == 1,
                    "Different supports")
        result[scope] = {m: metrics(v) for m, v in totals.items()}
    return result


def summary(sites, full):
    require([s["id"] for s in sites] == list(range(1, 26)), "Wrong site list")
    require(all(len(s["allow"]) == 3 and all(type(b) is bool for b in s["allow"])
                for s in sites), "Missing decisions")
    require(all(sum(s["pixels"]["mend"]) <= 10000 and
                sum(s["runs21"]["mend"]) <= 16000 for s in sites), "Invalid site size")
    common = [s for s in sites if all(s["allow"])]
    used = [s["id"] for s in sites if sum(s["pixels"]["mend"])]
    drops = [pool([s for s in sites if s["id"] != i]) for i in used]
    ranges = {}
    for scope in SCOPES:
        ranges[scope] = {}
        for other in MODELS[1:]:
            diffs = []
            for value in drops:
                a, b = (value[scope][m]["f05"] for m in ("mend", other))
                if a is not None and b is not None:
                    diffs.append(a-b)
            ranges[scope][other] = [len(diffs), min(diffs), max(diffs)] if diffs else None
    return {"labelled_sites": used, "common_sites": [s["id"] for s in common],
            "drop_one_mend_minus_other": ranges, "all": pool(sites),
            "common": pool(common), "whole": pool([full])}


def check(data):
    totals = summary(data["sites"], data["full_counts"])
    require(totals == data["summary"], "Aggregate drift")
    for scope in SCOPES:
        for method in MODELS:
            core = totals["all"][scope][method]["counts"]
            whole = totals["whole"][scope][method]["counts"]
            require(all(a <= b for a, b in zip(core, whole, strict=True)),
                    "Core exceeds whole ROI")
    return totals


def evaluate(intact_path=None):
    import numpy as np
    from ink_bridge_score import labels
    from prize_ink_run import WORK, PIN, PLAN
    from prize_ink_worker import sites, stencil
    from repair_bench import manifest
    from sources import MODEL_SHA, ROOT, sha

    batch = WORK / "prediction"
    lock = batch / "manifest.sha256"
    require(sha(PLAN) == PIN and lock.read_text() == manifest(batch), "Invalid seal")
    for line in (WORK / "code.sha256").read_text().splitlines():
        digest, path = line.split("  ", 1)
        require(sha(ROOT / path) == digest, "Code drift")
    stamp = sha(lock)
    info = json.loads((batch / "decisions.json").read_text())
    if intact_path is None:
        intact_path = ROOT / "outputs/ink-bridge-139/control/intact-scores.npy"
        require(sha(intact_path) ==
                "b9b6934932c63efa2f5fe82c7b170816ded3efda12d0e5385b29b91465f360d5",
                "Intact control changed")
    values = {}
    for m in MODELS:
        a = np.load(intact_path if m == "intact" else batch / f"{m}.npy", allow_pickle=False)
        require(a.shape == (1024, 1024) and a.dtype == np.float32
                and np.isfinite(a).all() and a.min() >= 0 and a.max() <= 1,
                "Invalid score map")
        values[m] = a >= .5
    tags, missing = stencil()
    require(np.count_nonzero(tags) == 250000 and missing.sum() == 460000, "ROI drift")
    y, valid = labels(False)
    rows = []
    for i, (s, r) in enumerate(zip(sites(), info["sites"], strict=True), 1):
        require(all(r[k] == v for k, v in s.items()) and r["nodes"] == 25,
                "Mask mismatch")
        yy, xx = np.nonzero(tags == i)
        box = np.s_[yy.min():yy.max()+1, xx.min():xx.max()+1]
        require(tags[box].shape == (100, 100) and np.all(tags[box] == i),
                "Expected solid 100² core")
        counts = measure(y[box], valid[box], {m: a[box] for m, a in values.items()})
        rows.append({"id": i, "allow": [r["allow"][m] for m in MODELS[:3]], **counts})
    full = measure(y, valid, values)
    result = {"prediction_sha256": stamp, "plan_sha256": PIN, "model_sha256": MODEL_SHA,
              "native_sha256": info["native"], "gapfill_commit": info["gapfill"],
              "interrupted_rays": int(missing.sum()), "threshold": .5,
              "stacks": json.loads((batch / "stacks.json").read_text()),
              "sites": rows, "full_counts": full, "summary": summary(rows, full)}
    require(manifest(batch) == lock.read_text() and sha(lock) == stamp, "Seal changed")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", type=Path)
    args = p.parse_args()
    if args.check:
        result = json.loads(args.check.read_text())
    else:
        result = evaluate()
        path = Path(__file__).parent / "docs/prize/ink.json"
        if path.exists():
            require(json.loads(path.read_text()) == result, "Local result differs")
        else:
            check(result)
            path.write_text(json.dumps(result, allow_nan=False, separators=(",", ":"))+"\n")
    totals = check(result)
    print("Labelled sites", totals["labelled_sites"])
    for scope in SCOPES:
        for key in MODELS:
            print(scope, key, totals["all"][scope][key])


if __name__ == "__main__":
    main()
