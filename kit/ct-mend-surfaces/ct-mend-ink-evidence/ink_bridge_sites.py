"""Fixed joint masks on the existing 1024-pixel w035 ROI, selected without labels."""

from itertools import product

import numpy as np

import mend
from confirm_sites import stencil
from geometry import MESH
from sources import CACHE, CT, ROI, ROOT

DOC = ROOT / "docs/ink-bridge"
SHAPES = ("disc5", "gap3", "square3")


def sites():
    return [
        {"index": 3 * i + j, "y": y, "x": x, "shape": SHAPES[(i + j) % 3]}
        for (i, y), (j, x) in product(
            enumerate((130, 147, 164)), enumerate((111, 128, 145))
        )
    ]


def box(r, rings):
    shape = np.array(stencil(r["shape"]).shape)
    start = np.array([r["y"], r["x"]]) - shape // 2
    return tuple(map(slice, start - rings, start + shape + rings))


def masks():
    result = np.zeros((291, 262), np.uint8)
    for r in sites():
        m = stencil(r["shape"])
        if np.any(result[box(r, 0)][m]):
            raise ValueError("Mask overlap")
        result[box(r, 0)][m] = r["index"] + 1
    for r in sites():
        if not np.array_equal(result[box(r, 4)] > 0, np.pad(stencil(r["shape"]), 4)):
            raise ValueError("Neighbors intersect another hole")
    return result


def tiles():
    return product(*(range(q.start, q.stop, 128) for q in ROI))


def tilebox(y, x):
    start = np.floor(np.array([y, x]) / 20).astype(int) - 1
    end = np.floor((np.array([y, x]) + 128) / 20).astype(int) + 3
    return tuple(map(slice, start, end))


def masked():
    grid = mend.read_mesh(CACHE / MESH)[0]
    tags = masks()
    if grid.shape != (*tags.shape, 3) or any(
        mend.invalid(grid[tilebox(y, x)]).any() for y, x in tiles()
    ):
        raise ValueError("Source ROI is incomplete")
    grid[tags > 0] = -1
    return grid


def keys():
    grid = masked()
    raw = set()

    def add(cut):
        if mend.invalid(cut).all():
            return
        lo, hi = mend.bounds(cut)
        for idx in product(
            *(range(a, b + 1) for a, b in zip(lo // 128, (hi - 1) // 128, strict=True))
        ):
            raw.add(CT + "/0/" + "/".join(map(str, idx)))

    for r in sites():
        add(grid[box(r, 2)])
    for y, x in tiles():
        add(grid[tilebox(y, x)])
    return sorted(raw)


if __name__ == "__main__":
    import json

    for filename, data in (("sites.json", sites()), ("keys.json", keys())):
        path = DOC / filename
        if path.exists():
            if json.loads(path.read_text()) != data:
                raise ValueError("Plan changed")
        else:
            with path.open("x") as f:
                f.write(json.dumps(data, indent=2) + "\n")
    print(len(sites()), int(np.count_nonzero(masks())), len(keys()))
