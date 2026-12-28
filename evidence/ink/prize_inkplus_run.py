"""Seal masked predictions before intact controls or any label access."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from curvature import SEGMENTS, load_mesh
from repair_bench import manifest
from sources import CACHE, CT, ROOT, digest_list, sha

from prize_inkplus_data import CHUNK_PIN, PLAN, WORK, keys, local, masked, sites

EXE = ROOT / "outputs/qa/vcalt01/inpaint"
PIN = "998ea48b8f59797335c4b37eebedc9132ddffdfdbec7e49ba295d82ab0ab0955"
CODE = [
    "ct_mend",
    "fold_mend",
    "strain_mend",
    "risk_mend",
    "sheet_repair",
    "grid_mend",
    "grid_review",
    "gapfill_reference",
    "edge_ablation",
    "geometry",
    "curvature",
    "mend",
    "repair_baseline",
    "repair_bench",
    "repair_figures",
    "repair_sites",
    "sources",
    "natural_sites",
    "registered_grid",
    "tile_support",
    "sparse_ct",
    "native/__init__",
    "spring_review",
    "archive_render",
    "ink",
    "prize_inkplus_worker",
]


def seal(path, value):
    if path.exists():
        if path.read_text() != value:
            raise ValueError("Seal changed: " + str(path))
    else:
        with path.open("x") as f:
            f.write(value)


def run(pilot=False):
    if sha(WORK / "plan.json") != PIN:
        raise ValueError("Input manifest changed")
    plan = json.loads((WORK / "plan.json").read_text())
    if plan["plan"] != sha(PLAN) or list(sites()) != plan["jobs"]:
        raise ValueError("Plan changed")
    mesh = load_mesh(SEGMENTS["w035"])
    rows = plan["jobs"]
    if pilot:
        rows = [
            r
            for r in rows
            if r["group"] == "centre"
            and all(local(k).is_file() for k in keys(masked(mesh, r)))
        ][:2]
    dest = WORK / "pilot-final" if pilot else WORK
    dest.mkdir(parents=True, exist_ok=True)
    code = [k + ".py" for k in CODE] + ["docs/repair/natural.json"]
    fixed = [
        *code,
        "prize_inkplus_data.py",
        "prize_inkplus_run.py",
        "docs/prize/inkplus-plan.md",
    ]
    seal(dest / "code.sha256", digest_list(ROOT, fixed))
    raw = sorted({k for r in rows for k in keys(masked(mesh, r))})
    inputs = "".join(f"{sha(local(k))}  {k}\n" for k in raw)
    if not pilot and (
        sha(WORK / "chunks.sha256") != CHUNK_PIN
        or inputs != (WORK / "chunks.sha256").read_text()
        or raw != plan["tiles"]
    ):
        raise ValueError("CT changed")
    others = [CT + "/0/.zarray", CT + "/.zattrs", "seed42.pth"]
    src = SEGMENTS["w035"].mesh
    seal(
        dest / "assets.sha256",
        digest_list(
            CACHE,
            [
                *others,
                *[src + "/" + f for f in ("meta.json", "x.tif", "y.tif", "z.tif")],
            ],
        ),
    )
    for stage in ("masked", "control"):
        out = dest / stage
        lock = dest / (stage + ".sha256")
        if lock.exists():
            seal(lock, manifest(out))
            continue
        with (
            tempfile.TemporaryDirectory(dir=dest) as tmp,
            tempfile.TemporaryDirectory(dir=dest) as spool,
        ):
            stage_root = Path(tmp)
            for k in code:
                target = stage_root / k
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / k, target)
            for k in [*raw, *others]:
                target = stage_root / "outputs/cache" / k
                target.parent.mkdir(parents=True, exist_ok=True)
                target.symlink_to(local(k))
            arr = np.stack([masked(mesh, r, stage == "masked") for r in rows])
            np.save(stage_root / "charts.npy", arr, allow_pickle=False)
            before = manifest(stage_root)
            seal(dest / (stage + "-inputs.sha256"), before)
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-I",
                    "prize_inkplus_worker.py",
                    str(Path(spool) / "sealed"),
                    str(EXE),
                    stage,
                ],
                cwd=stage_root,
                check=True,
                env=dict(
                    os.environ,
                    VECLIB_MAXIMUM_THREADS="1",
                    OPENBLAS_NUM_THREADS="1",
                    OMP_NUM_THREADS="1",
                ),
            )
            if manifest(stage_root) != before:
                raise ValueError("Inputs changed")
            if out.exists():
                raise FileExistsError(out)
            (Path(spool) / "sealed").rename(out)
        seal(lock, manifest(out))
        print(stage, "sealed", sha(lock), flush=True)
    seal(dest / "code.sha256", digest_list(ROOT, fixed))


if __name__ == "__main__":
    run("--pilot" in sys.argv)
