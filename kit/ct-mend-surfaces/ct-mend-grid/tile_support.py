"""On-demand L0 ZYX sampling for CT Mend. No Zarr fill values or dense CT box."""

import json
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np
from scipy import ndimage

from sparse_ct import MissingSamples, Support


def _vector(a):
    a = np.asarray(a)
    if a.shape != (3,) or a.dtype.kind not in "iu" or (a < 0).any() or (a > 2**52).any():
        raise ValueError("Expected a nonnegative integer ZYX triple")
    return a.astype(np.int64)


def _header(root):
    try:
        scale = json.loads((root / ".zattrs").read_text())["multiscales"][0]
        axes = [a["name"] if isinstance(a, dict) else a for a in scale["axes"]]
        if axes != ["z", "y", "x"] or str(scale["datasets"][0]["path"]) != "0":
            raise ValueError("Expected ZYX, level 0")
        doc = json.loads((root / "0/.zarray").read_text())
        size, step = _vector(doc["shape"]), _vector(doc["chunks"])
        sep = doc.get("dimension_separator", ".")
        if (
            doc["zarr_format"] != 2
            or doc["dtype"] != "|u1"
            or doc["order"] != "C"
            or doc["compressor"] is not None
            or doc["filters"] not in (None, [])
            or sep not in (".", "/")
            or np.any(step < 8)
            or np.any(step > 512)
        ):
            raise ValueError("Expected raw C-order uint8 Zarr v2 chunks")
    except (KeyError, TypeError, IndexError) as exc:
        raise ValueError("Malformed Zarr header") from exc
    return size, step, sep


class TileSupport(Support):
    """A logical CT box. needed and missing retain all observed L0 keys."""

    def __init__(self, root, lo, hi):
        root = Path(root)
        size, self._step, self._sep = _header(root)
        self._root = root / "0"
        self._lo, self._hi = _vector(lo), _vector(hi)
        if np.any(self._hi <= self._lo) or np.any(self._hi > size):
            raise ValueError("Invalid CT extent")
        self.shape = tuple(map(int, self._hi - self._lo))
        self._first = self._lo // self._step
        self._bases = 2 * ((self._hi - 1) // self._step - self._first + 1)
        if np.prod(self._bases.astype(float)) >= 2**63:
            raise ValueError("CT index range too large")
        self._bytes = int(self._step.prod())
        self.count = 0
        self.needed = set()
        self.missing = set()

    def _groups(self, points):
        """Group by lower-corner chunk plus the axes crossing a chunk seam."""
        code = np.zeros(points.shape[1], dtype=np.int64)
        for axis, a in enumerate(points):
            n = self.shape[axis]
            # SciPy visits both corners even for zero weights. At the last
            # voxel it mirrors the second corner back to n-2 (or 0 if n=1).
            lower = np.minimum(a.astype(np.int64), max(0, n-2)) + self._lo[axis]
            chunk, offset = np.divmod(lower, self._step[axis])
            code *= self._bases[axis]
            code += 2 * (chunk - self._first[axis])
            if n > 1:
                code += offset == self._step[axis]-1
        order = np.argsort(code, kind="stable")
        sorted_codes = code[order]
        breaks = np.flatnonzero(np.diff(sorted_codes)) + 1
        groups = []
        for ids in np.split(order, breaks):
            if not ids.size:
                continue
            label = np.asarray(np.unravel_index(code[ids[0]], self._bases))
            chunk, seam = self._first + label//2, label%2
            end = (chunk+1)*self._step
            lo = np.where(seam, end-1, np.maximum(self._lo, end-self._step))
            hi = np.where(seam, end+1, np.minimum(self._hi, end))
            keys = {}
            for delta in product(*(range(int(x)+1) for x in seam)):
                key = chunk + delta
                keys[self._sep.join(map(str, key))] = key * self._step
            groups.append((ids, lo, hi, keys))
        return groups

    def _check(self, groups):
        names = {name for _, _, _, keys in groups for name in keys}
        self.needed.update(names)
        missing = set()
        for name in sorted(names):
            p = self._root / name
            if not p.exists():
                missing.add(name)
            elif not p.is_file() or p.stat().st_size != self._bytes:
                raise ValueError("Incomplete CT chunk " + name)
        self.missing.update(missing)
        if missing:
            raise MissingSamples("missing sampled CT")

    def _block(self, lo, hi, keys, tile):
        # An interior group is a view. A seam group is only two voxels
        # thick on each crossing axis, including 2x2x2 corner crossings.
        if len(keys) > 1:
            out = np.empty(hi-lo, dtype="u1")
        for name, start in keys.items():
            a, b = np.maximum(lo, start), np.minimum(hi, start+self._step)
            src = tile(name)[tuple(map(slice, a-start, b-start))]
            if len(keys) == 1:
                return src
            out[tuple(map(slice, a-lo, b-lo))] = src
        return out

    def sample(self, coords, *, order, output):
        coords = np.asarray(coords)
        if (order != 1 or output != np.float32 or coords.ndim < 2
                or coords.shape[0] != 3 or coords.dtype.kind not in "iuf"
                or not np.isfinite(coords).all()):
            raise ValueError("Unexpected sampler")
        points = coords.reshape(3, -1)
        if np.any(points < 0) or np.any(points > np.subtract(self.shape, 1)[:, None]):
            raise MissingSamples("missing sampled CT")
        groups = self._groups(points)
        self._check(groups)

        @lru_cache(maxsize=min(32, max(1, (32 << 20)//self._bytes)))
        def tile(name):
            return np.memmap(self._root / name, dtype="u1", mode="r", shape=tuple(self._step))

        result = np.empty(points.shape[1], dtype=np.float32)
        for ids, lo, hi, keys in groups:
            block = self._block(lo, hi, keys, tile)
            # Subtract a local integer offset directly, never add the global
            # origin to floating-point coordinates and then subtract it again.
            local = points[:, ids] - (lo-self._lo)[:, None]
            result[ids] = ndimage.map_coordinates(block, local, order=1, output=np.float32)
        self.count += result.size
        return result.reshape(coords.shape[1:])
