"""Only after prediction lock, sample the intact grid and open the archived volume."""

import argparse
from pathlib import Path

import numpy as np

import ink_bridge_sites as base
import ink_t2_sites as second
import mend
from audit import verify_seal
from geometry import MESH
from ink_bridge_worker import raster
from repair_bench import manifest, write
from sources import (
    BUCKET,
    CACHE,
    ROI,
    ROOT,
    SURFACE,
    digest_list,
    inputs,
    prepare,
    read_volume,
    sha,
)


def check(batch, t2):
    reports = batch / "reports"
    pred = batch / "predictions"
    wanted = base.DOC / ("t2-protocol.sha256" if t2 else "protocol.sha256")
    if (reports / "implementation.sha256").read_text() != wanted.read_text():
        raise ValueError("Unregistered implementation")
    names = [s.split("  ", 1)[1] for s in wanted.read_text().splitlines()]
    if digest_list(ROOT, names) != wanted.read_text():
        raise ValueError("Changed source files")
    sealed = (reports / "predictions.sha256").read_text()
    if sealed != manifest(pred) or (
        pred / "geometry.sha256"
    ).read_text() != digest_list(pred, ["decisions.json", "geometry.npz"]):
        raise ValueError("Changed predictions")
    hashes = (base.DOC / ("t2-inputs.sha256" if t2 else "inputs.sha256")).read_text()
    if digest_list(CACHE, [s.split("  ", 1)[1] for s in hashes.splitlines()]) != hashes:
        raise ValueError("Changed raw data")
    return sha(reports / "predictions.sha256")


def retrieve(t2, online=False):
    if t2:
        path = second.SURFACE2
        files = [path + "/.zattrs", path + "/0/.zarray"] + [
            path + f"/0/0/{y // 128}/{x // 128}" for y, x in base.tiles()
        ]
        prepare(
            [(k, BUCKET + k, 28 * 128 * 128) for k in files],
            base.DOC / "t2-reference.sha256",
            online,
        )
    else:
        path = SURFACE
        prepare(inputs(), ROOT / "inputs.sha256", online)
    return read_volume(path, 0, (slice(None), *ROI))


def run(batch, t2, online=False):
    lock = check(batch, t2)
    if (batch / "manifest.sha256").exists():
        raise FileExistsError(batch)
    ref = batch / "control"
    ref.mkdir()
    if t2:
        from ink_t2_run import bind_chart

        bind_chart()
    raw = second.grid() if t2 else mend.read_mesh(CACHE / MESH)[0]
    intact = raster(raw, CACHE)
    archive = retrieve(t2, online)
    diff = np.abs(intact.astype(np.int16) - archive)
    print(
        "Raster differences",
        int(np.count_nonzero(diff)),
        int(diff.max()),
        float(diff.mean()),
        flush=True,
    )
    np.save(ref / "intact-stack.npy", intact, allow_pickle=False)
    import torch

    import ink

    torch.set_num_threads(4)
    state = ink.load_model(CACHE / "seed42.pth")
    score = ink.predict(intact, state)[0]
    np.save(ref / "intact-scores.npy", score, allow_pickle=False)
    if t2:
        target = ink.predict(archive, state)[0] if diff.any() else score
    else:
        path = ROOT / "outputs/pherc139-v1"
        verify_seal(path)
        target = np.load(path / "forward.npy", allow_pickle=False)
    np.save(ref / "archive-scores.npy", target, allow_pickle=False)
    if not diff.any() and not np.array_equal(score, target):
        raise ValueError("Ink control did not reproduce identical input")
    if check(batch, t2) != lock:
        raise ValueError("Seal changed")
    write(
        ref / "metrics.json",
        {
            "t2": t2,
            "prediction_seal": lock,
            "arrays_equal": bool(np.array_equal(score, target)),
            "voxel_count": diff.size,
            "changed": int(np.count_nonzero(diff)),
            "peak": int(diff.max()),
            "gray_mae": float(diff.mean()),
            "score_mae": float(np.abs(score - target).mean(dtype=float)),
            "flips": int(np.count_nonzero((score >= 0.5) != (target >= 0.5))),
            "control_code": sha(Path(__file__)),
        },
    )
    (batch / "reports/control.sha256").write_text(manifest(ref))
    print("Controls sealed", sha(batch / "reports/control.sha256"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("batch", type=Path)
    cli.add_argument("--t2", action="store_true")
    cli.add_argument("--online", action="store_true")
    args = cli.parse_args()
    run(args.batch, args.t2, args.online)
