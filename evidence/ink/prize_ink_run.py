"""Run the ink intervention with the project's offline, pinned solver package."""

import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import ink_bridge_run as bridge
import mend
import prize_ink_worker as worker
from geometry import MESH
from repair_bench import manifest
from sources import CACHE, ROOT, digest_list, sha

WORK = ROOT / "outputs/qa/prize-ink01"
PLAN = ROOT / "docs/prize/ink-plan.md"
PIN = "60e44c6b6563de893dbd89f5670391ff42eaeed77e577497185662a89fc39248"


def run():
    if sha(PLAN) != PIN:
        raise ValueError("Plan changed")
    dest = WORK / "prediction"
    dest.mkdir(parents=True)
    code = digest_list(ROOT, [*bridge.OWN, "prize_ink_worker.py", "prize_ink_run.py",
                              "docs/prize/ink-plan.md"])
    (WORK / "code.sha256").write_text(code)
    inputs = bridge.registered()
    with TemporaryDirectory() as tmp:
        stage = Path(tmp)
        bridge.stage(stage, inputs)
        shutil.copyfile(ROOT / "prize_ink_worker.py", stage / "prize_ink_worker.py")
        grid = mend.read_mesh(CACHE / MESH)[0]
        grid[worker.masks() > 0] = -1
        np.save(stage / "visible.npy", grid, allow_pickle=False)
        before = manifest(stage)
        (WORK / "inputs.sha256").write_text(before)
        subprocess.run([sys.executable, "-I", "-B", "prize_ink_worker.py", str(dest)],
                       cwd=stage, check=True)
        if manifest(stage) != before:
            raise ValueError("Inputs changed")
    lock = dest / "manifest.sha256"
    lock.write_text(manifest(dest))
    print("Prediction seal", sha(lock), flush=True)


if __name__ == "__main__":
    run()
