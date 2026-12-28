"""Surface rendering with axis-specific float32 centers for nonintegral TIFXYZ canvases."""

from pathlib import Path

import numpy as np

import mend
from archive_render import OFFSETS, fma32, linear_frame, sample32
from ink_bridge_sites import tiles
from ink_t2_sites import CANVAS, SHAPE, STEP
from sources import CACHE, CT, ROI


def phase(nodes, pixels, scale):
    """Grid origin offset relative to the integer canvas, in output pixels."""
    if nodes <= 0 or pixels <= 0 or not np.isfinite(scale) or not 0 < scale <= 1:
        raise ValueError("Invalid grid dimensions or pitch")
    center = np.float32(nodes * 0.5 / float(np.float32(scale)))
    return float(center) - 0.5 * (pixels - 1)


def axis(start, nodes, pixels, scale):
    if start < 0 or start % 128 or start + 128 > pixels:
        raise ValueError("Expected an interior aligned tile")
    delta = phase(nodes, pixels, scale)
    step = np.float32(scale)
    origin = np.float32(np.float32(start + delta) * step - 4 * float(step))
    return fma32(np.arange(4, 132, dtype=np.float32), step, origin)


def render(grid, root=CACHE):
    if grid.dtype != np.float32 or grid.shape != (*SHAPE, 3):
        raise ValueError("Expected w035 revision 2 float32 grid")
    slab = np.empty((28, 1024, 1024), dtype=np.uint8)
    for y, x in tiles():
        v, u = (
            axis(start, n, p, STEP)
            for start, n, p in zip((y, x), SHAPE, CANVAS, strict=True)
        )
        if mend.invalid(
            grid[
                int(v.min()) - 1 : int(v.max()) + 3, int(u.min()) - 1 : int(u.max()) + 3
            ]
        ).any():
            raise ValueError("Missing support")
        p, n = linear_frame(grid, u, v, emulate=True)
        zyx = fma32(n, OFFSETS, p)[..., ::-1]
        flat = zyx.reshape(-1, 3)
        lo = np.floor(flat.min(0)).astype(int)
        hi = np.floor(flat.max(0)).astype(int) + 2
        ct = mend.read_ct(Path(root) / CT, lo, hi)
        i, j = y - ROI[0].start, x - ROI[1].start
        slab[:, i : i + 128, j : j + 128] = sample32(ct, zyx - lo.astype("f"))
    return slab


def worker(folder):
    import torch

    import ink

    torch.set_num_threads(4)
    state = ink.load_model(CACHE / "seed42.pth")
    with np.load(folder / "geometry.npz", allow_pickle=False) as grids:
        for name in ("mend", "vc", "gapfill", "prior"):
            volume = render(grids[name])
            np.save(folder / f"{name}-stack.npy", volume, allow_pickle=False)
            score = ink.predict(volume, state)[0]
            np.save(folder / f"{name}-scores.npy", score, allow_pickle=False)
            print("Rendered", name, flush=True)


if __name__ == "__main__":
    import sys

    worker(Path(sys.argv[1]))
