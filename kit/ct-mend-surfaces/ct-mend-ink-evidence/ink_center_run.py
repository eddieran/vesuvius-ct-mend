"""Run the T2 center correction without re-selecting or re-estimating any surface."""

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from ink_bridge_sites import DOC
from repair_bench import manifest
from sources import ROOT, digest_list, sha

LOCK = "b0108409da2d0b05160deb4efae810187aa62ff80de48c094aed0ae55f447243"
FILES = (
    "ink_centered.py",
    "ink_center_run.py",
    "docs/ink-bridge/centered-plan.md",
    "docs/ink-bridge/t2-protocol.sha256",
)


def run(src, batch):
    if batch.exists() or batch.is_symlink():
        raise FileExistsError(batch)
    pred = batch / "predictions"
    reports = batch / "reports"
    pred.mkdir(parents=True)
    reports.mkdir()
    shutil.copyfile(DOC / "centered-plan.md", reports / "checkpoint.md")
    if (
        sha(src / "reports/predictions.sha256") != LOCK
        or manifest(src / "predictions")
        != (src / "reports/predictions.sha256").read_text()
    ):
        raise ValueError("Unexpected source geometry")
    for k in ("geometry.npz", "geometry.sha256", "decisions.json", "runtime.json"):
        shutil.copyfile(src / "predictions" / k, pred / k)
    for k in ("implementation.sha256", "plan.json"):
        shutil.copyfile(src / "reports" / k, reports / k)
    code = digest_list(ROOT, FILES)
    (reports / "renderer.sha256").write_text(code)
    from ink_bridge_control import check

    if check(src, True) != LOCK:
        raise ValueError("Unverified T2 run")
    from ink_bridge_run import stage
    from ink_t2_sites import keys
    from sources import CT

    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d) / "solver"
        stage(tmp, keys() + [CT + "/.zattrs", CT + "/0/.zarray", "seed42.pth"])
        for k in ("ink_t2_sites.py", "ink_centered.py"):
            shutil.copyfile(ROOT / k, tmp / k)
        # Only the sealed candidate grids are used. The staging helper includes
        # a historical redacted grid that is not an input to the renderer.
        (tmp / "visible.npy").rename(Path(d) / "unused-masked-grid.npy")
        frozen = manifest(tmp)
        (reports / "worker.sha256").write_text(frozen)
        subprocess.run(
            [
                sys.executable,
                "-I",
                "-B",
                "-c",
                "import sys,os,runpy;sys.path.insert(0,os.getcwd());runpy.run_module('ink_centered',run_name='__main__')",
                str(pred.resolve()),
            ],
            cwd=tmp,
            check=True,
        )
        if manifest(tmp) != frozen:
            raise ValueError("Changed inputs")
    if (
        code != digest_list(ROOT, FILES)
        or digest_list(pred, ["geometry.npz", "decisions.json"])
        != (pred / "geometry.sha256").read_text()
    ):
        raise ValueError("Source changed")
    (reports / "predictions.sha256").write_text(manifest(pred))
    print("Sealed", sha(reports / "predictions.sha256"), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("batch", type=Path)
    cli.add_argument("--source", type=Path, default=ROOT / "outputs/ink-bridge-t2")
    args = cli.parse_args()
    run(args.source, args.batch)
