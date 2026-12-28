"""Checked CT support for an isolated CT Mend worker. Never infer missing samples."""

import json
from itertools import product
from pathlib import Path

import numpy as np
from scipy import ndimage


class MissingSamples(RuntimeError):
    """One or more CT samples required by the numerical solver are unknown."""


def read(root, lo, hi, absent=None):
    """Read only complete raw chunks. In benchmark mode omissions must match the register."""
    root = Path(root)
    lo, hi = np.array(lo), np.array(hi)
    if (
        lo.shape != (3,)
        or hi.shape != (3,)
        or lo.dtype.kind not in "iu"
        or hi.dtype.kind not in "iu"
        or (lo < 0).any()
        or (hi <= lo).any()
        or np.prod((hi - lo).astype(float)) > 160e6
    ):
        raise ValueError("Invalid CT extent")
    header = json.loads((root / ".zattrs").read_text())["multiscales"][0]
    axes = [a["name"] if isinstance(a, dict) else a for a in header["axes"]]
    if axes != ["z", "y", "x"] or str(header["datasets"][0]["path"]) != "0":
        raise ValueError("Expected ZYX, level 0")
    folder = root / "0"
    doc = json.loads((folder / ".zarray").read_text())
    shape = np.array(doc["shape"])
    step = np.array(doc["chunks"])
    sep = doc.get("dimension_separator", ".")
    if (
        doc["zarr_format"] != 2
        or doc["dtype"] != "|u1"
        or doc["order"] != "C"
        or doc["compressor"] is not None
        or doc["filters"]
        or shape.shape != (3,)
        or step.shape != (3,)
        or step.dtype.kind not in "iu"
        or np.any(hi > shape)
        or np.any(step < 8)
        or np.any(step > 512)
        or sep not in (".", "/")
    ):
        raise ValueError("Requires raw Zarr v2 uint8 chunks")
    values = np.full(hi - lo, np.nan, dtype=np.float32)
    missing = []
    for key in product(
        *(range(a, b + 1) for a, b in zip(lo // step, (hi - 1) // step, strict=True))
    ):
        name = sep.join(map(str, key))
        file = folder / name
        if absent is not None and name in absent:
            missing.append(name)
            continue
        try:
            size = file.stat().st_size
        except FileNotFoundError:
            if absent is not None:
                raise
            missing.append(name)
            continue
        if size != int(step.prod()):
            raise ValueError("Incomplete CT chunk " + name)
        start = step * key
        a, b = np.maximum(lo, start), np.minimum(hi, start + step)
        raw = np.memmap(file, dtype="u1", mode="r", shape=tuple(step))
        values[tuple(map(slice, a - lo, b - lo))] = raw[
            tuple(map(slice, a - start, b - start))
        ]
        del raw
    return values, missing


class Support:
    """Logical uint8 ZYX volume. Expose only checked trilinear sampling."""

    ndim = 3
    dtype = np.dtype("u1")

    def __init__(self, values):
        if values.ndim != 3 or values.dtype != np.float32:
            raise ValueError(
                "Expected a float32 working buffer with NaN for missing CT"
            )
        self.values = values
        self.shape = values.shape
        self.count = 0

    def __array__(self, *args, **kwargs):
        raise TypeError("This sparse CT must be sampled via the checked adapter")

    def sample(self, coords, *, order, output):
        if order != 1 or output != np.float32 or not np.isfinite(coords).all():
            raise ValueError("Unexpected sampler")
        result = ndimage.map_coordinates(
            self.values, coords, order=1, output=np.float32, cval=np.nan
        )
        if not np.isfinite(result).all():
            raise MissingSamples("missing sampled CT")
        self.count += int(result.size)
        return result


def checked(volume, coords, **kw):
    if isinstance(volume, Support):
        return volume.sample(coords, **kw)
    return ndimage.map_coordinates(volume, coords, **kw)


class LocalSampling:
    map_coordinates = staticmethod(checked)

    def __getattr__(self, key):
        return getattr(ndimage, key)


def bind_worker():
    """Bind only the solver-local references in this dedicated process. SciPy is unchanged."""
    import sheet_repair
    import strain_mend

    if (
        sheet_repair.ndimage is not ndimage
        or strain_mend.map_coordinates is not ndimage.map_coordinates
    ):
        raise RuntimeError("Expected the original CT samplers")
    sheet_repair.ndimage = LocalSampling()
    strain_mend.map_coordinates = checked


def gapfill(big, values, lo):
    """Identical pinned gapfill geometry. Audit every raw cube before returning it."""
    import gapfill_reference as gf

    data = gf.sources()
    geometry = gf._module("geometry", data)
    Array = gf._module("volume", data).Array

    class Guarded(Array):
        def cubes(self, points, radius):
            result = super().cubes(points, radius)
            if not np.isfinite(result).all():
                raise MissingSamples("missing sampled CT")
            return result

    volume = Guarded(values, lo[::-1])
    center = tuple(n // 2 for n in big.shape[:2])
    if not np.all(big[center] == -1):
        raise ValueError("Unmasked center")
    out = big.copy()
    try:
        crop, m = geometry.window(big, *center)
    except geometry.Uncertain as exc:
        return out, False, f"window: {exc}"
    try:
        pred = geometry.propose(big[crop], m, volume)
    except MissingSamples:
        return out, False, "window: missing sampled CT"
    out[crop][m] = pred.grid[m]
    try:
        pred.check()
    except geometry.Uncertain as exc:
        return out, False, f"quality: {exc}"
    return out, True, "ok"
