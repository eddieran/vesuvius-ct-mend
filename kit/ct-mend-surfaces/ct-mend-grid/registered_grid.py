"""Geometry-only TIFXYZ interchange for registered CT Mend inputs.

Scale checks identify supported lattice spacings. Pairing a mesh with the
correct level-zero CT, bounding its support and protecting unchanged nodes
require the caller's registration and original mesh.
"""

import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

SCALES = (0.05, 0.048780741975823265, 0.05421589066481353)
_PLANES = ("x.tif", "y.tif", "z.tif")
_REQUIRED = {"meta.json", *_PLANES}
_REPAIR = {"repair.json", "repair.sha256"}


def _scale(values):
    if (
        not isinstance(values, (list, tuple, np.ndarray))
        or np.ma.isMaskedArray(values)
        or np.shape(values) != (2,)
    ):
        raise ValueError("Expected an XY scale pair")
    if not all(isinstance(v, (float, np.floating)) for v in values):
        raise ValueError("Expected two numeric scale values")
    pair = [float(v) for v in values]
    with np.errstate(over="ignore", invalid="ignore"):
        x, y = np.asarray(pair, dtype=np.float32)
    if x != y or not any(x == np.float32(s) for s in SCALES):
        raise ValueError("Unsupported or asymmetric mesh scale")
    return pair  # Preserve the supplied JSON precision on both axes.


def _validate(grid):
    if np.ma.isMaskedArray(grid):
        raise ValueError("Cannot discard a coordinate mask")
    a = np.asarray(grid)
    if a.ndim != 3 or a.shape[-1] != 3 or not a.size or a.dtype.kind != "f":
        raise ValueError("Expected a nonempty H x W x 3 floating-point mesh")
    with np.errstate(over="ignore", invalid="ignore"):
        xyz = a.astype(np.float32, copy=False)
    if not np.isfinite(xyz).all() or not np.array_equal(a, xyz):
        raise ValueError("Coordinates must be finite and lossless in float32")
    missing = (xyz == -1).all(-1)
    # VC accepts the origin as a vertex, while the historical solver fills it.
    if np.any((xyz < 0).any(-1) != missing) or (xyz == 0).all(-1).any():
        raise ValueError("Expected nonnegative, non-origin XYZ or (-1,-1,-1)")
    if missing.all():
        raise ValueError("No valid vertices")
    return xyz, ~missing


def _manifest(folder):
    lines = []
    for name in sorted(_REQUIRED | {"repair.json"}):
        with (folder / name).open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        lines.append(f"{digest}  {name}\n")
    return "".join(lines)


def _metadata(path):
    meta = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(meta, dict)
        or meta.get("format") != "tifxyz"
        or meta.get("type") != "seg"
    ):
        raise ValueError("Expected a TIFXYZ segment")
    if any(k.lower() in {"mask", "growth_exclusions"} for k in meta):
        raise ValueError("Review metadata masks or exclusions before importing")
    _scale(meta.get("scale"))
    # Some archived bounds are stale. Validate their layout but use the
    # coordinates themselves for any bounds calculation.
    if "bbox" in meta:
        box = np.asarray(meta["bbox"])
        if (
            box.shape != (2, 3)
            or box.dtype.kind not in "fiu"
            or not np.isfinite(box).all()
            or (box[0] > box[1]).any()
        ):
            raise ValueError("Expected ordered finite XYZ bounds")
    return meta


def read_grid(src: Path):
    """Return float32 XYZ and original metadata. Reject unsupported channels."""
    src = Path(src)
    if src.is_symlink() or not src.is_dir():
        raise ValueError("Expected a TIFXYZ directory")
    names = set()
    for path in src.iterdir():
        if path.is_symlink() or not path.is_file():
            raise ValueError("Expected regular files in the mesh directory")
        names.add(path.name)
    names.discard(".DS_Store")
    if names not in (_REQUIRED, _REQUIRED | _REPAIR):
        raise ValueError("Expected geometry without masks, exclusions or extra channels")
    if "repair.sha256" in names:
        if (src / "repair.sha256").read_text(encoding="ascii") != _manifest(src):
            raise ValueError("Repair checksum mismatch")
    meta = _metadata(src / "meta.json")
    planes = []
    for name in _PLANES:
        with Image.open(src / name) as tiff:
            if (
                tiff.format != "TIFF"
                or tiff.mode != "F"
                or tiff.n_frames != 1
                or tiff.tag_v2.get(258) != (32,)  # BitsPerSample
                or tiff.tag_v2.get(339) != (3,)  # IEEE floating point
                or tiff.tag_v2.get(277, 1) != 1  # SamplesPerPixel
                or tiff.tag_v2.get(274, 1) != 1  # Top-left orientation
                or (planes and tiff.size != planes[0].shape[::-1])
            ):
                raise ValueError("Expected aligned, single-page float32 TIFF planes")
            planes.append(np.array(tiff))
    xyz, _ = _validate(np.stack(planes, axis=-1))
    return xyz, meta


def export_grid(dest: Path, grid, scale, details: dict):
    """Stage, verify and publish a fresh segment. Never reuse the source UUID."""
    dest = Path(dest)
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    if not isinstance(details, dict):
        raise ValueError("Repair details must be a JSON object")
    xyz, valid = _validate(grid)
    points = xyz[valid]
    meta = {
        "format": "tifxyz",
        "type": "seg",
        "uuid": dest.name,
        "scale": _scale(scale),
        "bbox": [points.min(0).tolist(), points.max(0).tolist()],
    }
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".mend-") as tmp:
        staged = Path(tmp) / dest.name
        staged.mkdir()
        for i, name in enumerate(_PLANES):
            Image.fromarray(xyz[..., i]).save(staged / name)
        for name, payload in (("meta.json", meta), ("repair.json", details)):
            text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
            (staged / name).write_text(text, encoding="utf-8")
        (staged / "repair.sha256").write_text(_manifest(staged), encoding="ascii")
        again, saved = read_grid(staged)
        if again.tobytes() != xyz.tobytes() or saved != meta:
            raise ValueError("Mesh or metadata changed during TIFF encoding")
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        staged.rename(dest)
