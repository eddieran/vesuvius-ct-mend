"""Find enclosed 8-connected holes and plan a fixed local CT subset for each."""

import json
from itertools import product

import numpy as np
from scipy import ndimage

import mend
from sources import CACHE, ROOT

DOC = ROOT / "docs/folds"
SPEC = json.loads((ROOT / "docs/repair/natural.json").read_text())


def discover(points, minimum=4):
    if minimum < 1:
        raise ValueError("Minimum must be positive")
    components, count = ndimage.label(mend.invalid(points), np.ones((3, 3)))
    rows = []
    for k, box in enumerate(ndimage.find_objects(components), 1):
        cells = np.argwhere(components[box] == k)
        if len(cells) < minimum:
            continue
        at = [int(i + sl.start) for i, sl in zip(cells[0], box, strict=True)]
        try:
            crop, mask = mend.select(points, at)
        except ValueError:
            continue
        if int(mask.sum()) != len(cells):
            raise ValueError("Component size changed")
        lo, hi = mend.bounds(points[crop])
        rows.append(
            {"at": at, "nodes": len(cells), "lo": lo.tolist(), "hi": hi.tolist()}
        )
    return {"components": int(count), "minimum": minimum, "sites": rows}


def files(plan):
    volume = SPEC["volume"]
    items = {
        SPEC["mesh"] + "/" + k: 5 * 2**20
        for k in ("x.tif", "y.tif", "z.tif", "meta.json")
    }
    items.update({volume + "/" + k: 65536 for k in (".zattrs", "0/.zarray")})
    for row in plan["sites"]:
        for z, y, x in product(
            *(
                range(i // 128, (j - 1) // 128 + 1)
                for i, j in zip(row["lo"], row["hi"], strict=True)
            )
        ):
            items[f"{volume}/0/{z}/{y}/{x}"] = 128**3
    return items


if __name__ == "__main__":
    print(json.dumps(discover(mend.read_mesh(CACHE / SPEC["mesh"])[0]), indent=2))
