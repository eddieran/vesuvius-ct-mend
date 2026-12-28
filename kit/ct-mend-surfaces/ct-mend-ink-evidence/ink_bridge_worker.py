"""Work only in the extracted and redacted prediction tree. No labels, targets or audits."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def raster(grid, root):
    """Reproduce archive tiles from cropped CT, checking every interpolation neighbor."""
    import archive_render as ar
    import sparse_ct
    from ink_bridge_sites import masks, tilebox, tiles
    from sources import CT, ROI

    if grid.shape != (*masks().shape, 3) or grid.dtype != np.float32:
        raise ValueError("Expected a w035 mesh")
    slab = np.empty((28, 1024, 1024), dtype="u1")
    for y, x in tiles():
        support = grid[tilebox(y, x)]
        if not np.isfinite(support).all() or (support < 0).any():
            raise ValueError("Unknown vertex in rendering support")
        p, n = ar.linear_frame(
            grid, ar.raster32(x, fused=True), ar.raster32(y, fused=True), emulate=True
        )
        xyz = ar.fma32(n, ar.OFFSETS, p)[..., ::-1]
        flat = xyz.reshape(-1, 3)
        lo = np.floor(flat.min(0)).astype(int)
        hi = np.floor(flat.max(0)).astype(int) + 2
        ct, missing = sparse_ct.read(root / CT, lo, hi)
        local = xyz - lo.astype(np.float32)
        if missing:
            from itertools import product

            base = np.floor(local).astype(int)
            for step in product((0, 1), repeat=3):
                if not np.isfinite(ct[tuple(np.moveaxis(base + step, -1, 0))]).all():
                    raise ValueError(f"Incomplete raster support at {y},{x}")
        i, j = y - ROI[0].start, x - ROI[1].start
        slab[:, i : i + 128, j : j + 128] = ar.sample32(ct, local)
    return slab


def proposals(grid, out):
    import ct_mend
    import fold_mend
    import gapfill_reference
    import mend
    import native
    import sparse_ct
    from ink_bridge_sites import box, masks, sites
    from sources import CACHE, CT

    sparse_ct.bind_worker()
    tags = masks()
    if not (grid[tags > 0] == -1).all():
        raise ValueError("Incomplete erasure")
    models = {k: grid.copy() for k in ("mend", "gapfill", "vc", "prior")}
    # The entire intact rectangle plus all nine joint holes goes to the native routine.
    block = np.s_[119:176, 100:157]
    if not np.array_equal(mend.invalid(grid[block]), tags[block] > 0):
        raise ValueError("Unexpected holes")
    vc = native.inpaint_batch([grid[block]], methods=("upstream",))["upstream"][0]
    models["vc"][block] = vc
    rows = []
    for row in sites():
        cut = grid[box(row, 2)].copy()
        big = grid[box(row, 4)].copy()
        m = mend.invalid(cut)
        lo, hi = mend.bounds(cut)
        data, missing = sparse_ct.read(CACHE / CT, lo, hi)
        support = sparse_ct.Support(data)
        allow = {"vc": not mend.invalid(models["vc"][box(row, 2)]).any(), "prior": True}
        check = ct_mend.preflight(cut)
        models["prior"][box(row, 2)][m] = fold_mend.direction_prior(cut)[m]
        details = {}
        if check["reason"]:
            details["unsupported"] = check["reason"]
            allow["mend"] = False
        else:
            try:
                proposed, details, _ = ct_mend.solve(cut, support, lo)
            except sparse_ct.MissingSamples:
                details["unsupported"] = "missing sampled CT"
                allow["mend"] = False
            else:
                allow["mend"] = details["accepted"]
                models["mend"][box(row, 2)][m] = proposed[m]
        gap, ok, note = sparse_ct.gapfill(big, data, lo)
        allow["gapfill"] = bool(ok)
        models["gapfill"][box(row, 2)][m] = gap[2:-2, 2:-2][m]
        rows.append(
            {
                **row,
                "nodes": int(m.sum()),
                "allow": allow,
                "ct": details,
                "samples": support.count,
                "missing": missing,
                "gapfill_note": note,
            }
        )
    for guess in models.values():
        if not np.array_equal(guess[tags == 0], grid[tags == 0], equal_nan=True):
            raise ValueError("Changed fixed grid")
    np.savez(out / "geometry.npz", **models)
    usable = [k for k, v in models.items() if not mend.invalid(v[block]).any()]
    info = {
        "sites": rows,
        "numeric": usable,
        "native": native.binary_sha256(),
        "gapfill": gapfill_reference.REV,
    }
    (out / "decisions.json").write_text(
        json.dumps(info, allow_nan=False, indent=2) + "\n"
    )
    return {k: models[k] for k in usable}


def execute(out):
    import torch

    import ink
    from repair_bench import manifest
    from sources import CACHE, sha

    torch.set_num_threads(4)
    grid = np.load("visible.npy", allow_pickle=False)
    models = proposals(grid, out)
    lock = manifest(out)
    (out / "geometry.sha256").write_text(lock)
    print("Geometry sealed", sha(out / "geometry.sha256"), list(models), flush=True)
    state = ink.load_model(CACHE / "seed42.pth")
    for name, model in models.items():
        stack = raster(model, CACHE)
        np.save(out / (name + "-stack.npy"), stack, allow_pickle=False)
        scores = ink.predict(stack, state)[0]
        np.save(out / (name + "-scores.npy"), scores, allow_pickle=False)
        print("Sealed", name, flush=True)
    info = {"torch": torch.__version__, "numpy": np.__version__, "threads": 4}
    (out / "runtime.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    sys.path.insert(0, str(Path.cwd().resolve()))
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    execute(cli.parse_args().output)
