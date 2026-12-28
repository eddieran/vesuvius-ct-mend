"""Offline adapter for https://github.com/ARaggedyHeart/tifxyz-gapfill.

Run this module with --online once to cache the unchanged upstream sources
and MIT license (Copyright (c) 2026 Recordline contributors). No downloads
occur during comparison. The solver only requires NumPy and SciPy.
"""
import argparse
import hashlib
from pathlib import Path
import subprocess
from types import ModuleType

import numpy as np

REV = "be7ac6cc0cbceb7043df73731e21bee76b9fc764"
BASE = f"https://raw.githubusercontent.com/ARaggedyHeart/tifxyz-gapfill/{REV}/"
REF = Path(__file__).resolve().parent / "outputs/refs" / f"tifxyz-gapfill-{REV}"
SHA256 = {
    "LICENSE": "f54b8ee4676a2499f20458a44ba7eff69b8c9b9607320a4d223b60d62615f376",
    "geometry.py": "9af0f02e7acf5cc5283530f5cf9988c45b30f4c5187c3d85b6986aee8bbfc953",
    "volume.py": "7536cec58b2a993cb8912fabc03231b779107244d0926883fbc85d7ce1c45d69",
}


def sources(online=False):
    """Return verified bytes. Never replace an existing reference file."""
    out = {}
    for name, digest in SHA256.items():
        path = REF / name
        if path.is_file():
            data = path.read_bytes()
        elif online:
            data = subprocess.check_output([
                "curl", "-q", "-fsS", "--proto", "=https", "--retry", "2",
                "--max-time", "45", "--max-filesize", "32768", BASE + name])
        else:
            raise FileNotFoundError(f"Missing {path}. Run gapfill_reference.py --online")
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Unexpected SHA-256 for {path}")
        if online and not path.exists():
            REF.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as f:
                f.write(data)
        out[name] = data
    return out


def _module(name, data):
    # Execute only bytes just verified by sources(). Never resolve "geometry"
    # via sys.path, read a .pyc, or shadow this project's own geometry module.
    module = ModuleType("_gapfill_" + name)
    code = compile(data[name + ".py"], str(REF / (name + ".py")), "exec", dont_inherit=True)
    exec(code, module.__dict__)
    return module


def compare(points, ct, origin):
    """Score the central gap in a 20-voxel-step XYZ mesh using ZYX CT and origin.

    The caller checks metadata scale [0.05, 0.05] and masks the target with -1.
    A window refusal leaves the hole unfilled. A quality refusal returns the
    numeric proposal for paired analysis only, never for export.
    """
    points, ct, origin = map(np.asarray, (points, ct, origin))
    if (points.ndim != 3 or points.shape[-1] != 3 or not points.size
            or points.dtype.kind != "f"):
        raise ValueError("Expected floating-point XYZ coordinates")
    if (ct.ndim != 3 or ct.dtype != np.uint8 or origin.shape != (3,)
            or origin.dtype.kind not in "iu"):
        raise ValueError("Expected a uint8 ZYX volume and integer ZYX origin")
    data = sources()
    geometry = _module("geometry", data)
    volume = _module("volume", data).Array(ct, origin[::-1])
    center = tuple(n // 2 for n in points.shape[:2])
    if not np.all(points[center] == -1):
        raise ValueError("Expected a masked central vertex")
    out = points.copy()
    try:
        crop, mask = geometry.window(points, *center)
    except geometry.Uncertain as exc:
        return out, False, f"window: {exc}"
    candidate = geometry.propose(points[crop], mask, volume)
    out[crop][mask] = candidate.grid[mask]
    try:
        candidate.check()
    except geometry.Uncertain as exc:
        return out, False, f"quality: {exc}"
    return out, True, "ok"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--online", action="store_true", help="Fetch missing pinned files")
    for filename in sources(parser.parse_args().online):
        print(SHA256[filename], " ", REF / filename)
