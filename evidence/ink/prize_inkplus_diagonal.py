"""Reuse the sealed frame worker for the separately registered diagonal cohort."""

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

from prize_inkplus_corners import CHUNK_PIN, PLAN, WORK, local, site_rows
from prize_inkplus_data import keys, masked
from prize_inkplus_run import CODE, EXE, seal

PIN = "41b6abe4b504c68af6d9f4470ba98686303d7bc22e881f250d03824f88ff643c"


def run():
    rows = list(site_rows())
    mesh = load_mesh(SEGMENTS["w035"])
    code = [k + ".py" for k in CODE] + ["docs/repair/natural.json"]
    fixed = [
        *code,
        "prize_inkplus_data.py",
        "prize_inkplus_run.py",
        "prize_inkplus_corners.py",
        "prize_inkplus_diagonal.py",
        "docs/prize/inkplus-plan.md",
        "docs/prize/inkplus-corners-plan.md",
    ]
    seal(WORK / "code.sha256", digest_list(ROOT, fixed))
    raw = sorted({k for r in rows for k in keys(masked(mesh, r))})
    plan = json.loads((WORK / "plan.json").read_text())
    if (
        sha(WORK / "plan.json") != PIN
        or sha(WORK / "chunks.sha256") != CHUNK_PIN
        or plan != {"plan": sha(PLAN), "jobs": rows, "tiles": raw}
        or "".join(f"{sha(local(k))}  {k}\n" for k in raw)
        != (WORK / "chunks.sha256").read_text()
    ):
        raise ValueError("Unexpected CT, plan or jobs")
    src = SEGMENTS["w035"].mesh
    others = [CT + "/0/.zarray", CT + "/.zattrs", "seed42.pth"]
    seal(
        WORK / "assets.sha256",
        digest_list(
            CACHE,
            [
                *others,
                *[src + "/" + f for f in ("meta.json", "x.tif", "y.tif", "z.tif")],
            ],
        ),
    )
    for stage in ("masked", "control"):
        out = WORK / stage
        lock = WORK / (stage + ".sha256")
        if lock.exists():
            seal(lock, manifest(out))
            continue
        with tempfile.TemporaryDirectory(dir=WORK) as tmp:
            spool = Path(tmp)
            stage_root = spool / "input"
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
            seal(WORK / (stage + "-inputs.sha256"), before)
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-I",
                    "prize_inkplus_worker.py",
                    str(spool / "sealed"),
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
            if manifest(stage_root) != before or out.exists():
                raise ValueError("Inputs or destination changed")
            (spool / "sealed").rename(out)
        seal(lock, manifest(out))
        print(stage, "sealed", sha(lock), flush=True)
    seal(WORK / "code.sha256", digest_list(ROOT, fixed))


if __name__ == "__main__":
    run()
