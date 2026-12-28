"""Validate the centered T2 raster against every registered archive tile."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

import ink_bridge_control as control
import ink_centered as centered
from ink_bridge_score import evaluate
from ink_center_run import FILES, LOCK
from ink_t2_sites import CANVAS, SHAPE, STEP
from repair_bench import manifest, write
from sources import ROOT, digest_list, sha


def compare(before, after, ref):
    if any(
        a.shape != (28, 1024, 1024) or a.dtype != np.uint8 for a in (before, after, ref)
    ):
        raise ValueError("Unexpected surface stack")
    groups = {}
    for y in range(8):
        for x in range(8):
            key = "calibration" if y < 2 and x < 2 else "remaining"
            group = groups.setdefault(
                key,
                {"tiles": 0, "voxels": 0, "before": 0, "after": 0, "exact_after": 0},
            )
            part = np.s_[:, y * 128 : y * 128 + 128, x * 128 : x * 128 + 128]
            group["tiles"] += 1
            group["voxels"] += ref[part].size
            group["before"] += int(np.count_nonzero(before[part] != ref[part]))
            diff = int(np.count_nonzero(after[part] != ref[part]))
            group["after"] += diff
            group["exact_after"] += int(diff == 0)
    return groups


def run(batch, source, verify):
    reports = batch / "reports"
    out = batch / "manifest.sha256"
    if verify:
        if manifest(batch) != out.read_text():
            raise ValueError("Changed batch")
    elif out.exists():
        raise FileExistsError(batch)
    if (
        digest_list(ROOT, FILES) != (reports / "renderer.sha256").read_text()
        or control.check(source, True) != LOCK
        or any(
            sha(batch / "predictions" / p) != sha(source / "predictions" / p)
            for p in (
                "geometry.npz",
                "decisions.json",
                "geometry.sha256",
                "runtime.json",
            )
        )
        or manifest(source) != (source / "manifest.sha256").read_text()
    ):
        raise ValueError("Changed T2 source or renderer")
    if not verify:
        with patch.object(control, "raster", centered.render):
            control.run(batch, True)
    stats = evaluate(batch, True)

    def array(root, key):
        return np.load(root / "control" / (key + ".npy"), allow_pickle=False)

    archive = control.retrieve(True)
    groups = compare(
        array(source, "intact-stack"), array(batch, "intact-stack"), archive
    )
    target = array(source, "archive-scores")
    if not np.array_equal(target, array(batch, "archive-scores")):
        raise ValueError("Different archived-volume predictions")
    original = json.loads((source / "control/metrics.json").read_text())
    if (
        sum(x["before"] for x in groups.values()) != original["changed"]
        or sum(x["after"] for x in groups.values()) != stats["control"]["changed"]
    ):
        raise ValueError("Tile totals disagree")
    results = {
        "source": sha(source / "manifest.sha256"),
        "audit": sha(Path(__file__)),
        "renderer": sha(reports / "renderer.sha256"),
        "geometry": sha(batch / "predictions/geometry.npz"),
        "phase_yx": [
            centered.phase(n, p, STEP) for n, p in zip(SHAPE, CANVAS, strict=True)
        ],
        "tiles": groups,
        "exact_scores_vs_previous_archive": bool(
            np.array_equal(target, array(batch, "intact-scores"))
        ),
        "original": original,
        "centered": stats["control"],
    }
    for name, data in (("metrics", stats), ("centering", results)):
        path = reports / (name + ".json")
        if verify:
            if data != json.loads(path.read_text()):
                raise ValueError("Changed " + name)
        else:
            write(path, data)
    if not verify:
        out.write_text(manifest(batch))
    print(groups, stats["control"])
    print(
        {
            k: m["vs_intact"]
            for k, m in stats["subsets"]["common"]["ink"]["methods"].items()
        }
    )
    print(sha(out))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("batch", type=Path)
    cli.add_argument("--source", type=Path, default=ROOT / "outputs/ink-bridge-t2")
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    run(args.batch, args.source, args.verify)
