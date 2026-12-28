"""A joint 25-gap intervention in one w035 region. Never supply labels to this process."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def sites():
    return [{"index": 5*i + j, "y": 127 + 10*i, "x": 108 + 10*j, "shape": "square2"}
            for i, j in np.ndindex(5, 5)]


def box(row, rings):
    return tuple(slice(row[k] - 2 - rings, row[k] + 3 + rings) for k in ("y", "x"))


def masks():
    tags = np.zeros((291, 262), np.uint8)
    for row in sites():
        tags[box(row, 0)] = row["index"] + 1
    for row in sites():
        window = tags[box(row, 4)] > 0
        if not np.array_equal(window, np.pad(np.ones((5, 5), bool), 4)):
            raise ValueError("Incomplete visible support")
    return tags


def stencil():
    """A ray needs four bilinear position nodes and four centred normal neighbours."""
    tags = masks()
    v, u = ((np.arange(i, i + 1024) + .5) / 20 for i in (2432, 2048))
    m, n = ((a+.5).astype(int) for a in (v, u))
    pixels = tags[np.ix_(m, n)]
    broken = pixels > 0
    for i, j in np.ndindex(2, 2):
        broken |= tags[np.ix_(v.astype(int)+i, u.astype(int)+j)] > 0
    for i, j in ((0, 1), (1, 0), (0, -1), (-1, 0)):
        broken |= tags[np.ix_(m+i, n+j)] > 0
    return pixels, broken


def blank(stack, broken, method):
    if method not in ("zero", "median") or not (~broken).any():
        raise ValueError("Bad control or no visible samples")
    result = stack.copy()
    result[:, broken] = 0 if method == "zero" else np.median(stack[:, ~broken], axis=1)[:, None]
    return result


def score(stack, state):
    """Feed even an all-zero tile. Its contribution must not vanish from the denominator."""
    import torch
    import ink

    h = torch.hann_window(128, periodic=False)
    w = torch.outer(h, h)
    weight = (w / w.max()).clamp_min(.001).numpy()
    result = np.zeros((1024, 1024), np.float32)
    support = np.zeros_like(result)
    empty = 0
    with torch.inference_mode():
        for i, j in np.ndindex(15, 15):
            tile = np.s_[64*i:64*i+128, 64*j:64*j+128]
            patch = stack[6:23, *tile]
            empty += int(not patch.any())
            a = torch.from_numpy(ink.normalize(patch))[None, None]
            result[tile] += ink.forward(state, a)[0].numpy() * weight
            support[tile] += weight
    if not np.isfinite(result).all() or (support <= 0).any():
        raise ValueError("Missing predictions")
    return result / support, empty


def main(out):
    import ink_bridge_sites as sites_api
    import ink_bridge_worker as bridge
    import ink
    import torch
    from sources import CACHE

    torch.set_num_threads(4)
    sites_api.box, sites_api.sites, sites_api.masks = box, sites, masks
    visible = np.load("visible.npy", allow_pickle=False)
    models = bridge.proposals(visible, out)
    if not {"vc", "mend", "gapfill"} <= set(models):
        raise ValueError("Incomplete numeric repairs")
    print("25 proposals per method", flush=True)
    _, broken = stencil()
    state = ink.load_model(CACHE / "seed42.pth")
    info = {}

    def evaluate(name, stack):
        values, empty = score(stack, state)
        np.save(out / (name+".npy"), values, allow_pickle=False)
        info[name] = {"stack_sha256": hashlib.sha256(stack.tobytes()).hexdigest(),
                      "empty_patches": empty}
        print(name, "sealed 225 windows,", empty, "empty", flush=True)

    reference = None
    for name in ("mend", "gapfill", "vc"):
        stack = bridge.raster(models[name], CACHE)
        if name == "mend":
            reference = stack[:, ~broken]
        elif not np.array_equal(reference, stack[:, ~broken]):
            raise ValueError("Interpolation stencil failed to include all changed rays")
        evaluate(name, stack)
    for name in ("zero", "median"):
        evaluate(name, blank(stack, broken, name))
    (out / "stacks.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    sys.path.insert(0, str(Path.cwd()))
    main(Path(sys.argv[1]))
