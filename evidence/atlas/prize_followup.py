"""Run the 300 supplementary cases with the same reference-free worker as ATLAS01."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from prize_sites import digest, safe
from prize_transfer import FIRST, ROOT, blend

D = ROOT / "job"


def read(p):
    return json.loads(p.read_text())


def lock():
    old = read(FIRST / "lock.json")
    base = Path(__file__).resolve().parent
    plan = base / "transfer-plan.md"
    if not plan.is_file():
        plan = base / "docs/prize/transfer-plan.md"
    (D / "pred").mkdir(parents=True, exist_ok=True)
    for k, h in old["isolated"].items():
        if k == "jobs.json":
            continue
        src = FIRST / "job" / k
        dest = D / k
        dest.parent.mkdir(exist_ok=True, parents=True)
        if not dest.exists():
            shutil.copyfile(src, dest)
        if digest(dest) != h:
            raise ValueError(k)
    sites = read(ROOT / "sites.json")
    assert len(sites) == 300 and not {r["scroll"] for r in sites}.intersection(
        r["scroll"] for r in read(FIRST / "sites.json")
    )
    jobs = []
    for r in sites:
        m = f"masked/{r['id']:04}.npy"
        tile = r["scan"] + "/" + r["block"]
        th = read(ROOT / "ct.json")[tile]
        for name, path, h in [
            (m, ROOT / m, r["sha"]),
            ("tiles/" + th, ROOT / "ct" / tile, th),
        ]:
            p = D / name
            p.parent.mkdir(exist_ok=True, parents=True)
            if not p.exists():
                p.symlink_to(path.resolve())
            if digest(p) != h:
                raise ValueError(name)
        jobs.append(
            dict(
                mask=m,
                tile="tiles/" + th,
                origin=[128 * int(n) for n in r["block"].split("/")],
            )
        )
    safe(D / "jobs.json", jobs)
    safe(
        ROOT / "lock.json",
        {
            p.name: digest(p)
            for p in [
                plan,
                base / "prize_transfer.py",
                base / "prize_followup.py",
                D / "jobs.json",
                ROOT / "ct.json",
                ROOT / "charts.json",
                ROOT / "sites.json",
                FIRST / "lock.json",
            ]
        },
    )


def seal():
    hashes = {p.name: digest(p) for p in (D / "pred").glob("*.json")}
    assert set(hashes) == {f"{i:04}.json" for i in range(300)}
    safe(ROOT / "freeze.json", {"predict": hashes, "lock": digest(ROOT / "lock.json")})
    print("sealed", digest(ROOT / "freeze.json"))


def solve():
    lock()
    cmd = [
        sys.executable,
        "-I",
        "-B",
        "-c",
        "import os,sys,runpy;sys.path.insert(0,os.getcwd());runpy.run_module('prize_worker',run_name='__main__')",
    ]
    workers = [subprocess.Popen(cmd + [str(i)], cwd=D) for i in range(3)]
    if any([p.wait() for p in workers]):
        raise ValueError("job failed")
    seal()


def score():
    lock()
    if not (ROOT / "freeze.json").exists():
        raise ValueError("run solve first")
    seal()
    from prize_score import aggregate

    rows = []
    for i, r in enumerate(read(ROOT / "sites.json")):
        ref = ROOT / "charts" / (r["chart"] + ".npy")
        assert digest(ref) == read(ROOT / "charts.json")[ref.name]
        x, y = r["x"], r["y"]
        g = np.load(ref)[y - 6 : y + 7, x - 6 : x + 7]
        cut = np.load(D / f"masked/{i + 1:04}.npy")
        m = cut[..., 0] < 0
        assert np.array_equal(cut[~m], g[~m]) and (g >= 0).all()
        data = read(D / f"pred/{i:04}.json")
        pred = data["xyz"]
        pred["blend"] = blend(pred["plate"], pred["mend"])
        row = dict(
            id=i + 1,
            scroll=r["scroll"],
            chart=r["chart"],
            band=r["band"],
            x=x,
            y=y,
            ss={},
            peak={},
            nodes=int(m.sum()),
            pass_base=data["info"]["base"] and not data["info"]["warn"],
        )
        for k in ("mend", "plate", "blend", "gapfill"):
            if k not in pred:
                continue
            assert np.shape(pred[k]) == g[m].shape
            d = np.linalg.norm((np.asarray(pred[k]) - g[m]) * r["um"], axis=1)
            row["ss"][k] = float(d @ d)
            row["peak"][k] = float(d.max())
        rows.append(row)
    keys = ["mend", "plate", "blend"]
    totals = dict(
        all=aggregate(rows, keys),
        common=aggregate(rows, keys + ["gapfill"]),
        passed=aggregate([r for r in rows if r["pass_base"]], keys),
        by_family={
            k: aggregate([r for r in rows if r["scroll"] == k], keys)
            for k in sorted({r["scroll"] for r in rows})
        },
    )
    safe(
        ROOT / "scores.json",
        dict(seal=digest(ROOT / "freeze.json"), rows=rows, summary=totals),
    )
    print(totals)


if __name__ == "__main__":
    {"solve": solve, "score": score}[sys.argv[1]]()
