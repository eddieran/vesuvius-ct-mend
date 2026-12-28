"""Freeze the inputs and solver in a separate directory, run and seal before scoring."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

from prize_sites import ROOT, digest, safe

BASE = Path(__file__).resolve().parent
S = BASE.parent.parent / "kit/ct-mend-surfaces"
GRID = S / "ct-mend-grid" if S.exists() else BASE
CODE = ROOT / "job"


def load(p):
    return json.loads(p.read_text())


def stage():
    sys.path.insert(0, str(GRID))
    import gapfill_reference as gf

    sites = load(ROOT / "sites.json")
    if [s["id"] for s in sites] != list(range(1, 601)):
        raise ValueError("unexpected masks")
    (CODE / "pred").mkdir(parents=True, exist_ok=True)

    def copy(f, name):
        target = CODE / name
        target.parent.mkdir(exist_ok=True, parents=True)
        if not target.exists():
            shutil.copyfile(f, target)
        if digest(f) != digest(target):
            raise ValueError("changed " + name)

    sources = "ct_mend fold_mend strain_mend risk_mend sheet_repair grid_mend grid_review gapfill_reference edge_ablation geometry curvature mend repair_baseline repair_bench repair_figures repair_sites sources natural_sites registered_grid tile_support sparse_ct native/__init__".split()
    for n in sources:
        copy(GRID / (n + ".py"), n + ".py")
    copy(GRID / "docs/repair/natural.json", "docs/repair/natural.json")
    copy((S if S.exists() else BASE) / "spring_review.py", "spring_review.py")
    copy(BASE / "prize_worker.py", "prize_worker.py")
    for n in gf.sources():
        copy(gf.REF / n, "outputs/refs/" + gf.REF.name + "/" + n)
    for rel, h in load(ROOT / "ct.json").items():
        if digest(ROOT / "ct" / rel) != h:
            raise ValueError("changed block")
    jobs = []
    for s in sites:
        mask = f"masked/{s['id']:04}.npy"
        if digest(ROOT / mask) != s["sha"]:
            raise ValueError("changed mask")
        block = s["scan"] + "/" + s["block"]
        if block not in load(ROOT / "ct.json"):
            raise ValueError("unknown tile")
        tile = "tiles/" + digest(ROOT / "ct" / block)
        for dest, src in ((mask, ROOT / mask), (tile, ROOT / "ct" / block)):
            target = CODE / dest
            target.parent.mkdir(exist_ok=True, parents=True)
            if not target.exists():
                target.symlink_to(src.resolve())
            if not target.samefile(src):
                raise ValueError("wrong data link")
        jobs.append(
            dict(
                mask=mask,
                tile=tile,
                origin=[128 * int(v) for v in s["block"].split("/")],
            )
        )
    safe(CODE / "jobs.json", jobs)
    plan = (
        (BASE / "docs/prize/atlas-plan.md")
        if not S.exists()
        else BASE / "atlas-plan.md"
    )
    state = {
        p.name: digest(p)
        for p in [
            ROOT / "sites.json",
            ROOT / "ct.json",
            ROOT / "charts.json",
            plan,
            *[
                BASE / ("prize_" + k + ".py")
                for k in ["worker", "source", "charts", "sites", "run"]
            ],
        ]
    }
    state["isolated"] = {
        str(f.relative_to(CODE)): digest(f)
        for f in CODE.rglob("*")
        if f.is_file()
        and not f.is_symlink()
        and "pred" not in f.parts
        and f.name != "vc.json"
    }
    safe(ROOT / "lock.json", state)
    print("Locked", digest(ROOT / "lock.json"), flush=True)


def seal():
    stage()
    h = {f.name: digest(f) for f in sorted((CODE / "pred").glob("*.json"))}
    assert set(h) == {f"{i:04}.json" for i in range(600)}
    assert len(load(CODE / "vc.json")) == 600
    safe(
        ROOT / "freeze.json",
        dict(pred=h, vc=digest(CODE / "vc.json"), lock=digest(ROOT / "lock.json")),
    )
    print("Frozen", digest(ROOT / "freeze.json"))


def main(action):
    if action == "seal":
        return seal()
    stage()
    if action == "lock":
        return
    cmd = [
        sys.executable,
        "-I",
        "-B",
        "-c",
        "import os,sys,runpy;sys.path.insert(0,os.getcwd());runpy.run_module('prize_worker',run_name='__main__')",
    ]
    if action == "vc":
        if (CODE / "vc.json").exists():
            raise ValueError("already ran")
        subprocess.run(cmd + ["vc"], cwd=CODE, check=True)
    elif action == "solve":
        processes = [subprocess.Popen(cmd + [str(k)], cwd=CODE) for k in range(3)]
        if any([p.wait() for p in processes]):
            raise RuntimeError("incomplete")
    else:
        raise ValueError(action)


if __name__ == "__main__":
    main(sys.argv[1])
