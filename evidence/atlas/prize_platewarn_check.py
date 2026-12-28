"""Post-score accounting and standalone check using only public arithmetic."""

import json
import math
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
DOC = BASE / "docs/prize" if (BASE / "docs/prize").is_dir() else BASE
KEYS = ("model", "elastic", "disagreement", "bend", "direction")


def read(path):
    return json.loads(path.read_text())


def rank(scores, count):
    missing = {i for i, s in enumerate(scores) if s is None}
    pool = [i for i, s in enumerate(scores) if s is not None]
    if not all(math.isfinite(scores[i]) for i in pool):
        raise ValueError("non-finite score")
    return missing | set(
        sorted(pool, key=lambda i: -scores[i])[: max(count - len(missing), 0)]
    )


def summary(rows, labels, thresholds):
    if len(rows) != 300 or len(labels) != 300 or set(thresholds) != {"90", "95"}:
        raise ValueError("missing cases or thresholds")
    for i, (r, l) in enumerate(zip(rows, labels, strict=True), 1):
        if r["id"] != i or l["id"] != i or set(r["score"]) != set(KEYS):
            raise ValueError("unexpected scores")
    bad = {i for i, r in enumerate(labels) if r["peak"]["plus"] > r["um"]}
    added = {i for i in bad if labels[i]["peak"]["plate"] <= labels[i]["um"]}

    def tally(held):
        keep = [r for i, r in enumerate(labels) if i not in held]
        if not keep:
            raise ValueError("no retained predictions")
        return dict(
            review=len(held),
            retain=len(keep),
            caught=len(held & bad),
            miss=len(bad - held),
            below_limit_reviewed=len(held - bad),
            miss_ids=sorted(i + 1 for i in bad - held),
            added_caught=sorted(i + 1 for i in held & added),
            peak=max(r["peak"]["plus"] for r in keep),
            rmse=math.sqrt(
                math.fsum(r["ss"]["plus"] for r in keep) / sum(r["n"] for r in keep)
            ),
        )

    scores = {k: [r["score"][k] for r in rows] for k in KEYS}
    cohorts = {}
    for goal, t in sorted(thresholds.items()):
        hold = {i for i, v in enumerate(scores["model"]) if v is None or v >= t}
        budget = 300 - 3 * int(goal)
        cohorts[goal] = dict(
            threshold=tally(hold),
            fixed_budget={k: tally(rank(s, budget)) for k, s in scores.items()},
            matched_to_threshold={
                k: tally(rank(s, len(hold))) for k, s in scores.items()
            },
        )
    return dict(
        all=tally(set()),
        added=sorted(i + 1 for i in added),
        groups=cohorts,
        invalid={k: s.count(None) for k, s in scores.items()},
    )


def build():
    from prize_platewarn import OUT, ROOT, lock
    from prize_sites import digest, safe

    pins = read(ROOT / "freeze.json")
    if read(ROOT / "lock.json") != lock() or pins != {
        k: digest(ROOT / k) for k in ("lock.json", "ranks.json")
    }:
        raise ValueError("scores not intact")
    model = read(ROOT / "fit.json")
    rows = read(ROOT / "ranks.json")
    labels = read(OUT / "evaluation.json")["rows"]
    report = dict(
        rows=rows,
        thresholds=model["thresholds"],
        retained=model["retained"],
        fitted=model["fit_size"],
        seal=digest(ROOT / "freeze.json"),
        summary=summary(rows, labels, model["thresholds"]),
    )
    safe(ROOT / "report.json", report)
    return report


if __name__ == "__main__":
    report = build() if sys.argv[1:] == ["--local"] else read(DOC / "platewarn.json")
    labels = read(DOC / "plateplus.json")["heldout"]["rows"]
    result = summary(report["rows"], labels, report["thresholds"])
    if result != report["summary"]:
        raise ValueError("counts changed")
    print("invalid", result["invalid"])
    for name, g in result["groups"].items():
        print(name, "training threshold", g["threshold"])
        for mode in ["fixed_budget", "matched_to_threshold"]:
            print(
                mode,
                {
                    k: (r["review"], r["caught"], r["miss"], r["added_caught"])
                    for k, r in g[mode].items()
                },
            )
