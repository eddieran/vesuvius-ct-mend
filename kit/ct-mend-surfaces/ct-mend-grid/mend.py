"""Generate a reviewable TIFXYZ patch from a registered level-0 CT volume."""

import argparse
import hashlib
import json
import tempfile
from itertools import product
from pathlib import Path

import numpy as np
import zarr
from PIL import Image
from scipy import ndimage

from sheet_repair import estimate


def read_mesh(folder):
    if any(f.stem.lower() in {"mask", "growth_exclusions"} for f in folder.iterdir()):
        raise ValueError("A masked mesh needs explicit review of its exclusions")
    meta = json.loads((folder / "meta.json").read_text())
    if meta.get("format") != "tifxyz" or meta.get("type") != "seg":
        raise ValueError("Expected a TIFXYZ segment")
    scale = np.asarray(meta.get("scale", []))
    if scale.shape != (2,) or not np.allclose(scale, 0.05, atol=1e-7, rtol=0):
        raise ValueError("Expected .05 mesh scale on both axes")
    planes = []
    for axis in "xyz":
        with Image.open(folder / (axis + ".tif")) as tiff:
            if tiff.mode != "F" or len(planes) and tiff.size != planes[0].shape[::-1]:
                raise ValueError("Expected aligned float32 TIFFs")
            planes.append(np.array(tiff))
    return np.stack(planes, -1), meta


def invalid(mesh):
    return (mesh < 0).any(-1) | (mesh == 0).all(-1) | ~np.isfinite(mesh).all(-1)


def select(mesh, at):
    """Tight crop with two rings, for one user-selected enclosed component."""
    missing = invalid(mesh)
    if len(at) != 2 or not all(0 <= i < n for i, n in zip(at, missing.shape)):
        raise ValueError("Expected an in-bounds (row, column)")
    labels, _ = ndimage.label(missing, np.ones((3, 3)))
    k = labels[tuple(at)]
    if not k:
        raise ValueError("The requested point is already present")
    box = ndimage.find_objects(labels)[k - 1]
    if any(sl.start < 2 or sl.stop + 2 > n for sl, n in zip(box, missing.shape)):
        raise ValueError("The hole is not surrounded by two intact rings")
    crop = tuple(slice(sl.start - 2, sl.stop + 2) for sl in box)
    mask = labels[crop] == k
    if np.any(missing[crop] != mask):
        raise ValueError("Other gaps intersect the required support")
    if max(mask.shape) > 39 or mask.sum() > 1024:
        raise ValueError("Gap exceeds working limits")
    return crop, mask


def bounds(visible):
    pts = visible[~invalid(visible)][:, ::-1]
    return np.floor(pts.min(0)).astype(int) - 38, np.ceil(pts.max(0)).astype(int) + 40


def read_ct(root, lo, hi):
    """Fail closed on missing data rather than silently accepting Zarr fill values."""
    if (lo < 0).any() or (hi <= lo).any() or np.prod((hi - lo).astype(float)) > 160e6:
        raise ValueError("Invalid or oversized CT extent")
    header = json.loads((root / ".zattrs").read_text())["multiscales"][0]
    axes = [a["name"] if isinstance(a, dict) else a for a in header["axes"]]
    if axes != ["z", "y", "x"] or str(header["datasets"][0]["path"]) != "0":
        raise ValueError("Expected level 0 in ZYX order")
    folder = root / "0"
    desc = json.loads((folder / ".zarray").read_text())
    if (
        desc["zarr_format"] != 2
        or desc["dtype"] != "|u1"
        or desc["order"] != "C"
        or desc["compressor"] is not None
        or desc["filters"]
        or len(desc["shape"]) != 3
        or len(desc["chunks"]) != 3
        or (hi > desc["shape"]).any()
    ):
        raise ValueError("Expected raw C-order uint8 Zarr v2 with complete support")
    shape = np.array(desc["chunks"])
    sep = desc.get("dimension_separator", ".")
    if sep not in (".", "/") or np.any(shape < 8) or np.any(shape > 512):
        raise ValueError("Unsupported chunk geometry")
    for key in product(
        *(range(a, b + 1) for a, b in zip(lo // shape, (hi - 1) // shape))
    ):
        p = folder / sep.join(map(str, key))
        if not p.is_file() or p.stat().st_size != np.prod(shape):
            raise ValueError("Missing or incomplete CT chunk " + str(p))
    return zarr.open_array(folder, mode="r")[tuple(map(slice, lo, hi))]


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def export(dest, mesh, scale, details):
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".mend-") as tmp:
        staged = Path(tmp) / dest.name
        _encode(staged, mesh, scale, details)
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        staged.rename(dest)


def _encode(dest, mesh, scale, details):
    dest.mkdir()
    for k, c in enumerate("xyz"):
        Image.fromarray(mesh[..., k].astype(np.float32)).save(dest / (c + ".tif"))
    # Do not copy stale per-vertex channels, area, bbox or UUID from a source segment.
    meta = {"format": "tifxyz", "type": "seg", "scale": scale, "uuid": dest.name}
    (dest / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    (dest / "repair.json").write_text(
        json.dumps(details, indent=2, allow_nan=False) + "\n"
    )
    again, _ = read_mesh(dest)
    if not np.array_equal(again, mesh, equal_nan=True):
        raise ValueError("Mesh changed during TIFF encoding")
    paths = sorted(dest.iterdir())
    (dest / "repair.sha256").write_text(
        "".join(f"{checksum(p)}  {p.name}\n" for p in paths)
    )


def repair(folder, volume, dest, at):
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    for src in (folder, volume):
        if dest.resolve().is_relative_to(src.resolve()):
            raise ValueError("Output must be outside both inputs")
    mesh, meta = read_mesh(folder)
    crop, mask = select(mesh, at)
    cut = mesh[crop].copy()
    cut[mask] = -1
    lo, hi = bounds(cut)
    ct = read_ct(volume, lo, hi)
    pred, info, _ = estimate(cut, ct, lo)
    if info["reject"]:
        raise ValueError("No candidate exported: " + ", ".join(info["reject"]))
    out = mesh.copy()
    out[crop][mask] = pred[mask]
    fixed = np.ones(mesh.shape[:2], bool)
    fixed[crop][mask] = False
    if not np.array_equal(out[fixed], mesh[fixed], equal_nan=True):
        raise ValueError("Changed a fixed point")
    details = {
        "status": "Candidate for CT review. Sheet identity is unverified.",
        "at": list(at),
        "source": folder.name,
        "volume": volume.name,
        "voxel_bounds_zyx": [lo.tolist(), hi.tolist()],
        "input_hashes": {
            f: checksum(folder / f) for f in ("x.tif", "y.tif", "z.tif", "meta.json")
        },
        "ct_sha256": hashlib.sha256(ct.tobytes()).hexdigest(),
        "diagnostics": info,
    }
    export(dest, out, meta["scale"], details)
    return details


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mesh", type=Path)
    parser.add_argument(
        "volume", type=Path, help="Local registered Zarr v2 root containing 0/"
    )
    parser.add_argument("output", type=Path, help="New TIFXYZ directory")
    parser.add_argument(
        "--at", nargs=2, required=True, type=int, metavar=("ROW", "COL")
    )
    args = parser.parse_args()
    print(json.dumps(repair(args.mesh, args.volume, args.output, args.at), indent=2))
