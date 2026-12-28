"""Freeze the five-family protocol, run masked prediction, then score separately."""

import json
import shutil
import subprocess
import sys

import numpy as np

from prize_plateplus_fit import (
    BASE,
    DEV,
    OUT,
    TEST,
    aggregate,
    checked,
    read,
    score,
    target,
)
from prize_sites import digest, safe

JOB = OUT / "job"
DOCS = BASE / "docs/prize" if (BASE / "docs/prize").exists() else BASE
WORKER = ["prize_plateplus.py", "prize_plateplus_curve.py", "prize_plateplus_worker.py"]
CODE = WORKER + ["prize_plateplus_" + k + ".py" for k in ["fit", "run", "data", "base"]]


def lock():
    controls = read(OUT / "weights.json")
    if {f[:9] for f in controls["families"]} & {s[:9] for s in TEST}:
        raise ValueError("family collision")
    if len(controls["families"]) != 15:
        raise ValueError("wrong training group")
    rows = [r for r, _, _ in checked(OUT)]
    if {r["scroll"] for r in rows} != TEST or len(rows) != 300:
        raise ValueError("unknown population")
    for f in TEST:
        for b in range(3):
            if sum(r["scroll"] == f and r["band"] == b for r in rows) != 20:
                raise ValueError("missing sites")
    for k in WORKER:
        src, dest = BASE / k, JOB / k
        if not dest.exists():
            shutil.copyfile(src, dest)
        if digest(src) != digest(dest):
            raise ValueError("changed worker")
    safe(JOB / "correction.json", {k: controls[k] for k in ["plus", "geom"]})
    for name, h in read(OUT / "ct.json").items():
        if digest(OUT / "ct" / name) != h:
            raise ValueError("changed evaluation CT")
    paths = [BASE / k for k in CODE] + [
        DOCS / "plateplus-plan.md",
        DOCS / "plateplus-freeze.md",
        JOB / "correction.json",
        OUT / "weights.json",
        OUT / "development.json",
        OUT / "sites.json",
        OUT / "ct.json",
        OUT / "charts.json",
        OUT / "lock.json",
        OUT / "freeze.json",
    ]
    pins = {p.name: digest(p) for p in paths}
    pins.update({d.name: digest(d / "lock.json") for d in DEV})
    pins["dev01"] = digest(DEV[0] / "gate.json")
    pins["dev02"] = digest(DEV[1] / "freeze.json")
    safe(OUT / "correction-lock.json", pins)
    return digest(OUT / "correction-lock.json")


def apply():
    before = lock()
    cmd = "import os, sys;sys.path.insert(0,os.getcwd());import prize_plateplus_worker as w; w.main()"
    subprocess.run([sys.executable, "-I", "-B", "-c", cmd], check=True, cwd=JOB)
    if lock() != before:
        raise ValueError("changed inputs")
    safe(
        OUT / "correction-freeze.json",
        {"lock": before, "pred": digest(JOB / "plus.json")},
    )
    print("sealed", digest(OUT / "correction-freeze.json"))


def evaluate():
    seal = read(OUT / "correction-freeze.json")
    if seal != {"lock": lock(), "pred": digest(JOB / "plus.json")}:
        raise ValueError("frozen ledger mismatch")
    rows = []
    for (r, j, raw), answers in zip(checked(OUT), read(JOB / "plus.json"), strict=True):
        g = target(OUT, r, np.load(JOB / j["mask"], allow_pickle=False))
        p = {
            k: np.asarray(raw["xyz"][k])
            for k in ("plate", "mend", "gapfill")
            if k in raw["xyz"]
        }
        p["blend"] = 0.9 * p["plate"] + 0.1 * p["mend"]
        rows.append(score(r, dict(p, **answers), g))
    keys = ["plate", "mend", "blend", "geom", "plus"]
    summary = {
        "all": aggregate(rows, keys),
        "common": aggregate(
            [r for r in rows if "gapfill" in r["ss"]], keys + ["gapfill"]
        ),
        "families": {
            f: aggregate([r for r in rows if r["scroll"] == f], keys)
            for f in sorted(TEST)
        },
        "bands": {
            b: aggregate([r for r in rows if r["band"] == i], keys)
            for i, b in enumerate(["low", "middle", "high"])
        },
        "sizes": {
            str(n): aggregate([r for r in rows if r["n"] == n], keys) for n in (9, 25)
        },
        "without": {
            f: aggregate([r for r in rows if r["scroll"] != f], keys)
            for f in sorted(TEST)
        },
    }
    report = dict(
        seal=digest(OUT / "correction-freeze.json"), summary=summary, rows=rows
    )
    safe(OUT / "evaluation.json", report)
    print(json.dumps(summary["all"], indent=1))
    for unit in ["families", "bands", "sizes"]:
        for name, item in summary[unit].items():
            print(name, *[round(item["methods"][k]["rmse"], 4) for k in keys])


if __name__ == "__main__":
    {"predict": apply, "score": evaluate}[sys.argv[1]]()
