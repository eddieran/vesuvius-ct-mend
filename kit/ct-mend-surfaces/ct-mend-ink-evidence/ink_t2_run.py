"""Run only as a dedicated CLI. Swap coordinate conventions without modifying frozen sources."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np


def raster32(start, *, fused):
    import archive_render as ar
    from ink_t2_sites import STEP

    if not fused:
        raise ValueError("Expected fused raster")
    step = np.float32(STEP)
    origin = np.float32(np.float32(start + 0.5) * step - 4 * float(step))
    return ar.fma32(np.arange(4, 132, dtype=np.float32), step, origin)


def bind_chart():
    """Local bindings are process-scoped. Preserve the original solver and input files."""
    import archive_render
    import ink_bridge_sites
    import ink_t2_sites

    archive_render.raster32 = raster32
    ink_bridge_sites.sites = ink_t2_sites.sites
    ink_bridge_sites.masks = ink_t2_sites.masks
    ink_bridge_sites.tilebox = ink_t2_sites.tilebox


def second(batch, online):
    import ink_bridge_run as first
    import ink_t2_sites as t2
    from sources import BUCKET, CT, ROOT, WEIGHTS, prepare

    doc = first.DOC

    def inputs(online):
        names = json.loads((doc / "t2-keys.json").read_text())
        if (
            len(names) != 343
            or names != sorted(set(names))
            or any(not k.startswith(CT + "/0/") or ".." in Path(k).parts for k in names)
        ):
            raise ValueError("Unregistered volume")
        raw = names + [CT + "/.zattrs", CT + "/0/.zarray"]
        grid = [t2.MESH2 + "/" + k for k in ("x.tif", "y.tif", "z.tif", "meta.json")]
        prepare(
            [(k, BUCKET + k, 128**3) for k in raw + grid]
            + [("seed42.pth", WEIGHTS, 138360039)],
            doc / "t2-inputs.sha256",
            online,
        )
        if t2.keys() != names or t2.sites() != json.loads(
            (doc / "t2-sites.json").read_text()
        ):
            raise ValueError("Different T2 sites")
        return raw + ["seed42.pth"]

    stage = first.stage

    def workspace(tmp, assets):
        stage(tmp, assets)
        # Retain the implementation and route the CLI through the T2 bindings.
        (tmp / "ink_bridge_worker.py").rename(tmp / "frozen_worker.py")
        for name in ("ink_t2_sites.py", "ink_t2_run.py"):
            shutil.copyfile(ROOT / name, tmp / name)
        (tmp / "ink_bridge_worker.py").write_text(
            "import sys, os\nfrom pathlib import Path\nsys.path.insert(0,os.getcwd())\n"
            "from ink_t2_run import bind_chart\nbind_chart()\n"
            "from frozen_worker import execute\nexecute(Path(sys.argv[1]))\n"
        )

    first.OWN = (
        *first.OWN,
        "ink_t2_run.py",
        "ink_t2_sites.py",
        *[
            "docs/ink-bridge/" + k
            for k in (
                "t2-keys.json",
                "t2-inputs.sha256",
                "t2-sites.json",
                "t2-plan.md",
                "alignment.json",
            )
        ],
    )
    first.masked = t2.masked
    first.sites = t2.sites
    first.registered = inputs
    first.stage = workspace
    if not batch.exists():
        batch.parent.mkdir(exist_ok=True, parents=True)
    first.run(batch, online)
    shutil.copyfile(doc / "t2-plan.md", batch / "reports/t2-plan.md")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("batch", type=Path)
    cli.add_argument("--online", action="store_true")
    args = cli.parse_args()
    second(args.batch, args.online)
