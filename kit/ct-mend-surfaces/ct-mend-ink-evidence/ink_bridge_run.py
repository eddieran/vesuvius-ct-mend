"""Prepare the CT-only prediction experiment. No ink masks or intact surface raster."""

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile

import numpy as np

import gapfill_reference
from geometry import MESH
from ink_bridge_sites import DOC, keys, masked, sites
from repair_bench import manifest, write
from sources import BUCKET, CACHE, CT, ROOT, WEIGHTS, digest_list, prepare, sha

ARCHIVE = ROOT / "outputs/ct-mend-sampling/ct-mend-sampling-review.zip"
FIXED = "08c2f053def997a566303ffd649cc8d8e8de20db174af694936d980355969b90"
COPY = ("ink_bridge_sites.py", "ink_bridge_worker.py", "archive_render.py", "ink.py")
OWN = (
    *COPY,
    "ink_bridge_run.py",
    "sources.py",
    "confirm_sites.py",
    "geometry.py",
    "mend.py",
    "docs/confirmation/shapes.json",
    "docs/ink-bridge/plan.md",
    "docs/ink-bridge/sites.json",
    "docs/ink-bridge/keys.json",
    "docs/ink-bridge/inputs.sha256",
    "docs/ink-bridge/absent.json",
    "requirements.txt",
)


def registered(online=False):
    grid = [MESH + "/" + x for x in ("x.tif", "y.tif", "z.tif", "meta.json")]
    headers = [CT + "/.zattrs", CT + "/0/.zarray"]
    expected = json.loads((DOC / "keys.json").read_text())
    absent = json.loads((DOC / "absent.json").read_text())
    if (
        sites() != json.loads((DOC / "sites.json").read_text())
        or len(expected) != 342
        or expected != sorted(set(expected))
        or absent != sorted(set(absent))
        or not set(absent) <= set(expected)
    ):
        raise ValueError("Unexpected registered inputs")
    raw = []
    for k in expected:
        t = k.removeprefix(CT + "/0/").split("/")
        if (
            not k.startswith(CT + "/0/")
            or len(t) != 3
            or not all(x.isdigit() for x in t)
        ):
            raise ValueError("Non CT resource")
        if k not in absent:
            raw.append(k)
    prepare(
        [(k, BUCKET + k, 128**3) for k in raw + headers + grid]
        + [("seed42.pth", WEIGHTS, 138360039)],
        DOC / "inputs.sha256",
        online,
    )
    if keys() != expected:
        raise ValueError("Changed visible CT bounds")
    return raw + headers + ["seed42.pth"]


def stage(tmp, assets):
    if sha(ARCHIVE) != FIXED:
        raise ValueError("Changed package")
    with ZipFile(ARCHIVE) as z:
        if z.testzip():
            raise ValueError("Corrupt solver package")
        for obj in z.namelist():
            rel = obj.removeprefix("ct-mend-sampling-review/")
            if (
                rel.endswith(".py")
                and ("/" not in rel or rel == "native/__init__.py")
                and not rel.startswith("test_")
            ) or rel in (
                "docs/confirmation/shapes.json",
                "docs/repair/natural.json",
                "docs/folds/volumes.json",
            ):
                target = tmp / rel
                target.parent.mkdir(exist_ok=True, parents=True)
                target.write_bytes(z.read(obj))
    for f in COPY:
        shutil.copyfile(ROOT / f, tmp / f)
    for f in (
        "sources.py",
        "confirm_sites.py",
        "geometry.py",
        "mend.py",
        "docs/confirmation/shapes.json",
    ):
        if sha(tmp / f) != sha(ROOT / f):
            raise ValueError("Different package code")
    for name in assets:
        if name != "seed42.pth" and not name.startswith(CT + "/"):
            raise ValueError("Non-CT solver input")
        path = tmp / "outputs/cache" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.symlink_to(CACHE / name)
    refs = tmp / "outputs/refs" / gapfill_reference.REF.name
    refs.mkdir(parents=True)
    for k, data in gapfill_reference.sources().items():
        (refs / k).write_bytes(data)
    np.save(tmp / "visible.npy", masked(), allow_pickle=False)


def run(batch, online=False):
    if batch.exists() or batch.is_symlink():
        raise FileExistsError(batch)
    reports = batch / "reports"
    reports.mkdir(parents=True)
    shutil.copyfile(DOC / "plan.md", reports / "checkpoint.md")
    pred = batch / "predictions"
    pred.mkdir()
    code = digest_list(ROOT, OWN)
    (reports / "implementation.sha256").write_text(code)
    write(reports / "plan.json", {"package": FIXED, "sites": sites()})
    assets = registered(online)
    gapfill_reference.sources(online)
    with tempfile.TemporaryDirectory() as work:
        tmp = Path(work)
        stage(tmp, assets)
        frozen = manifest(tmp)
        (reports / "worker.sha256").write_text(frozen)
        subprocess.run(
            [
                sys.executable,
                "-I",
                "-B",
                str(tmp / "ink_bridge_worker.py"),
                str(pred.resolve()),
            ],
            cwd=tmp,
            check=True,
        )
        if manifest(tmp) != frozen:
            raise ValueError("Prediction input changed")
    if digest_list(ROOT, OWN) != code:
        raise ValueError("Code changed during prediction")
    if (
        digest_list(pred, ["decisions.json", "geometry.npz"])
        != (pred / "geometry.sha256").read_text()
    ):
        raise ValueError("Geometry changed")
    (reports / "predictions.sha256").write_text(manifest(pred))
    print("Predictions sealed", sha(reports / "predictions.sha256"), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("batch", type=Path)
    cli.add_argument("--online", action="store_true")
    args = cli.parse_args()
    run(args.batch, args.online)
