"""Small W035 TIFXYZ to CT resampling experiment on a valid interior grid."""
import argparse
import itertools
import json
import re
from datetime import datetime, timezone

import numpy as np
from PIL import Image

from sources import BUCKET, CACHE, CT, ROOT, SEGMENT, SURFACE, digest_list, prepare, read_volume, sha

MESH = SEGMENT + "/mesh/20260317000000-on-20250728140407-9.362um.tifxyz"
Y, X, SIZE = 2944, 2560, 128
LOCK = ROOT / "geometry.sha256"


def basis(coord):
    """Catmull-Rom interpolation and derivative weights for four adjacent knots."""
    t = coord - np.floor(coord)
    w = np.stack([-t + 2*t**2 - t**3, 2 - 5*t**2 + 3*t**3,
                  t + 4*t**2 - 3*t**3, -t**2 + t**3], axis=-1)
    d = np.stack([-1 + 4*t - 3*t**2, -10*t + 9*t**2,
                  1 + 8*t - 9*t**2, -2*t + 3*t**2], axis=-1)
    return w * 0.5, d * 0.5


def grid_frame(mesh, u, v):
    """Evaluate interior patches and return sample positions and flipped unit normals in XYZ."""
    xs = np.floor(u).astype(int)[:, None] + np.arange(-1, 3)
    ys = np.floor(v).astype(int)[:, None] + np.arange(-1, 3)
    if xs.min() < 0 or ys.min() < 0 or xs.max() >= mesh.shape[1] or ys.max() >= mesh.shape[0]:
        raise ValueError("Incomplete cubic stencil")
    knots = mesh[ys[:, None, :, None], xs[None, :, None, :]]
    if not np.isfinite(knots).all() or np.any(knots < 0):
        raise ValueError("Missing mesh support")
    wx, dx = basis(u)
    wy, dy = basis(v)

    def interp(a, b):
        return np.einsum("xj,yi,yxijc->yxc", a, b, knots)

    n = -np.cross(interp(dx, wy), interp(wx, dy))
    length = np.linalg.norm(n, axis=-1, keepdims=True)
    if np.any(length < 1e-8):
        raise ValueError("Singular tangent frame")
    return interp(wx, wy), n / length


def positions(y=Y):
    folder = CACHE / MESH
    meta = json.loads((folder / "meta.json").read_text())
    sx, sy = meta["scale"]
    axes = []
    for axis in "xyz":
        with Image.open(folder / f"{axis}.tif") as tif:
            if tif.mode != "F" or tif.size != (262, 291):
                raise ValueError("Expected W035 float32 grid")
            axes.append(np.asarray(tif))
    mesh = np.stack(axes, axis=-1)
    p, n = grid_frame(mesh, (X + np.arange(SIZE) + 0.5) * sx, (y + np.arange(SIZE) + 0.5) * sy)
    xyz = p + (np.arange(28)[:, None, None, None] - 13.5) * n
    return xyz[..., ::-1]  # volume axes are ZYX


def bounds(zyx):
    coords = zyx.reshape(-1, 3)
    lo = np.floor(coords.min(axis=0)).astype(int)
    hi = np.floor(coords.max(axis=0)).astype(int) + 2  # trilinear upper neighbors
    return lo, hi


def trilinear(data, coords):
    base = np.floor(coords).astype(int)
    if base.min() < 0 or np.any(base + 1 >= data.shape):
        raise ValueError("Out-of-bounds sampling stencil")
    frac = coords - base
    values = np.zeros(coords.shape[:-1])
    for step in itertools.product((0, 1), repeat=3):
        weight = np.where(step, frac, 1 - frac).prod(axis=-1)
        values += weight * data[tuple(np.moveaxis(base + step, -1, 0))]
    return values.astype(np.float32)


def objects(neighbor=False):
    start_z = 42 if neighbor else 43
    top = Y - SIZE if neighbor else Y
    limits = {f"{MESH}/{obj}": 320000 for obj in ("meta.json", "x.tif", "y.tif", "z.tif")}
    for root in (CT, SURFACE):
        for suffix in (".zattrs", "0/.zarray"):
            limits[f"{root}/{suffix}"] = 65536
    for z, y, x in itertools.product((start_z, start_z+1), (30, 31), (31, 32)):
        limits[f"{CT}/0/{z}/{y}/{x}"] = 128**3
    limits[f"{SURFACE}/0/0/{top//SIZE}/{X//SIZE}"] = 28 * SIZE**2
    return [(key, BUCKET + key, limit) for key, limit in limits.items()]


def compare(a, b):
    a, b = a.ravel().astype(float), b.ravel().astype(float)
    return {"n": a.size, "pearson_r": float(np.corrcoef(a, b)[0, 1]),
            "mae": float(np.abs(a - b).mean())}


def run(out, online=False, *, neighbor=False):
    y = Y - SIZE if neighbor else Y
    lock = ROOT / "neighbor.sha256" if neighbor else LOCK
    start_z = 42 if neighbor else 43
    if out.is_symlink() or (out.exists() and any(out.iterdir())):
        raise FileExistsError(f"Use a fresh output directory: {out}")
    reports = out / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "checkpoint.md").write_text(
        f"PHerc. 139 W035, 28 × 128 × 128 at y={y}, x={X}. See docs/geometry.md.\n")
    prepare(objects(neighbor), lock, online)
    zyx = positions(y)
    lo, hi = bounds(zyx)
    if not np.array_equal(lo // 128, [start_z, 30, 31]) or not np.array_equal((hi-1) // 128, [start_z+1, 31, 32]):
        raise ValueError("CT region exceeds pinned chunks")
    ct = read_volume(CT, 0, tuple(map(slice, lo, hi)))
    local = trilinear(ct, zyx - lo)
    np.save(out / "render.npy", local, allow_pickle=False)
    render_hash = sha(out / "render.npy")

    ref = read_volume(SURFACE, 0, np.s_[:, y:y+SIZE, X:X+SIZE])
    if local.shape != ref.shape or ref.shape != (28, SIZE, SIZE) or not ref.any():
        raise ValueError("Unexpected reference")
    result = {
        "segment": SEGMENT, "origin_yx": [y, X], "shape_zyx": list(local.shape),
        "ct_zyx_start": lo.tolist(), "ct_zyx_stop": hi.tolist(), "ct_level": 0,
        "step_um": 9.362, "flip_normals": True, "offsets_voxels": [-13.5, 13.5],
        "files": {k: sha(ROOT / k) for k in ("geometry.py", lock.name, "sources.py", "requirements.txt")},
        "render_sha256": render_hash, "input_bytes": sum((CACHE/k).stat().st_size for k, _, _ in objects(neighbor)),
        "stack": compare(local, ref),
        "layer14_vs_14": compare(local[14], ref[14]),
        "layer14_vs_19": compare(local[14], ref[19]),
    }
    (reports / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    strip = np.hstack([local[14], ref[14], ref[19]])
    Image.fromarray(np.rint(strip).astype(np.uint8)).save(out / "layers.png")
    manifest = out / "manifest.sha256"
    manifest.write_text(digest_list(out, ["render.npy", "layers.png", "reports/metrics.json",
                                           "reports/checkpoint.md"]))
    print(json.dumps(result, indent=2))
    print(f"{sha(manifest)}  {manifest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--online", action="store_true")
    parser.add_argument("--name", default=datetime.now(timezone.utc).strftime("geometry-%Y%m%dT%H%M%S%fZ"))
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", args.name):
        parser.error("Use a simple batch name")
    run(ROOT / "outputs" / args.name, args.online)
