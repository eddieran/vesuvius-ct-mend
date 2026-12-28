"""Transfer geometry-only TIFXYZ from fixed L0 to moving L0 with an inverse TPS."""

import argparse
import hashlib
import json
import math
import re
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.distance import cdist

FILES = ("meta.json", "x.tif", "y.tif", "z.tif")
HEADERS = (".zattrs", "0/.zarray")


def require(ok, why):
    if not ok:
        raise ValueError(why)


def sha(path):
    require(
        path.is_file() and not path.is_symlink(), "Expected regular file " + path.name
    )
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fingerprint(folder, names):
    return hashlib.sha256("".join(sha(folder / k) for k in names).encode()).hexdigest()


def array(values, shape):
    a = np.asarray(values)
    require(
        a.shape == shape and a.dtype.kind in "iuf" and np.isfinite(a).all(),
        "Invalid dimensions or nonfinite values",
    )
    return a.astype(float)


def read_grid(folder):
    require(
        folder.is_dir()
        and not folder.is_symlink()
        and {p.name for p in folder.iterdir()} - {".DS_Store"} == set(FILES),
        "Expected only geometry and metadata",
    )
    meta = json.loads((folder / "meta.json").read_bytes())
    require(
        meta["format"] == "tifxyz"
        and meta["type"] == "seg"
        and isinstance(meta["uuid"], str)
        and meta["uuid"].strip(),
        "Bad TIFXYZ metadata",
    )
    scale = array(meta["scale"], (2,))
    require((scale > 0).all() and scale[0] == scale[1], "Invalid grid scale")
    planes = []
    for name in FILES[1:]:
        with Image.open(folder / name) as im:
            require(
                im.format == "TIFF"
                and im.mode == "F"
                and im.n_frames == 1
                and im.tag_v2.get(339) == (3,)
                and im.tag_v2.get(258) == (32,)
                and im.tag_v2.get(274, 1) == 1
                and im.tag_v2.get(277, 1) == 1,
                "Expected one top-left float32 plane per coordinate",
            )
            planes.append(np.array(im))
    g = np.stack(planes, axis=-1)
    valid = (g >= 0).all(-1)
    require(
        np.isfinite(g).all()
        and valid.any()
        and (g[~valid] == -1).all()
        and not (g == 0).all(-1).any(),
        "Invalid vertices or missing triples",
    )
    if "bbox" in meta:
        require(
            np.allclose(
                array(meta["bbox"], (2, 3)), bounds(g[valid]), rtol=0, atol=1e-3
            ),
            "Inconsistent XYZ bounds",
        )
    return g, valid, meta


def bounds(points):
    return [points.min(0).tolist(), points.max(0).tolist()]


def volume_shape(vol):
    require(
        not vol.is_symlink() and not (vol / "0").is_symlink(), "Unexpected Zarr link"
    )
    attrs = json.loads((vol / ".zattrs").read_bytes())["multiscales"][0]
    axes = [a if isinstance(a, str) else a["name"] for a in attrs["axes"]]
    level = attrs["datasets"][0]
    require(
        axes == list("zyx")
        and level["path"] == "0"
        and level["coordinateTransformations"]
        == [{"type": "scale", "scale": [1, 1, 1]}],
        "Expected native ZYX level zero",
    )
    z = json.loads((vol / "0/.zarray").read_bytes())
    require(
        z["zarr_format"] == 2
        and z["dtype"] == "|u1"
        and z["order"] == "C"
        and z["compressor"] is None
        and not z["filters"]
        and z.get("dimension_separator", ".") in ("/", ".")
        and all(
            len(z[k]) == 3 and all(type(n) is int and n > 0 for n in z[k])
            for k in ("shape", "chunks")
        ),
        "Invalid uint8 Zarr v2 header",
    )
    return np.array(z["shape"][::-1])


def inverse(points, fit):
    """Same native XYZ evaluation order and 2048-point batches as third_warp.points."""
    d = fit["deformation"]
    n = fit["fit"]["landmark_pairs"]
    require(
        fit["schema_version"] == "1.3.0"
        and fit["fit"]["model"] == "affine12"
        and d["model"] == "thin-plate-spline"
        and d["kernel"] == "-r"
        and type(n) is int
        and n >= 4,
        "Unsupported registration",
    )
    mat = np.linalg.inv(
        np.vstack((array(fit["transformation_matrix"], (3, 4)), [0, 0, 0, 1]))
    )
    for field, key in ((d, "moving_landmarks"), (d["inverse"], "fixed_landmarks")):
        c = array(field["control_points"], (n, 3))
        require(np.array_equal(c, array(fit[key], (n, 3))), "Landmark mismatch")
        w = array(field["weights"], (n, 3))
        b = array(field["affine"], (4, 3))
        o = array(field["centre"], (3,))
        s = field["scale"]
        require(
            type(s) in (int, float) and math.isfinite(s) and s > 0, "Invalid TPS scale"
        )
    # The final field is the stored inverse residual. No centering or pyramid shift.
    centers = (c - o) / s
    out = np.empty(points.shape, dtype=float)
    for j in range(0, len(points), 2048):
        y = points[j : j + 2048].astype(float)
        u = (y - o) / s
        off = b[0] + u @ b[1:] - cdist(u, centers) @ w
        out[j : j + len(y)] = y @ mat[:3, :3].T + mat[:3, 3] + off
    return out


def volume_name(name, key, pitch):
    m = re.fullmatch(r"(\d{14})-(\d+(?:\.\d+)?)um-.+\.zarr", name)
    require(
        m and m[1] == key and float(m[2]) == pitch and 0 < pitch < math.inf,
        "Wrong volume ID or spacing",
    )


def verify_source(source, manifest, expected):
    hashes = {}
    for line in manifest.read_text().splitlines():
        digest, key = line.split(None, 1)
        path = Path(key.removeprefix("*"))
        if path.name in FILES and (
            path.parent == Path(".")
            or source.resolve().parts[-len(path.parent.parts) :] == path.parent.parts
        ):
            require(path.name not in hashes, "Duplicate source digest")
            hashes[path.name] = digest
    require(
        set(hashes) == set(FILES)
        and hashlib.sha256("".join(hashes[k] for k in FILES).encode()).hexdigest()
        == expected,
        "Source manifest mismatch",
    )


def transfer(
    source,
    volume,
    transform,
    dest,
    *,
    from_id,
    to_id,
    source_um,
    target_um,
    sha256,
    source_manifest=None,
    allow_unidentified_source=False,
):
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    require(
        dest.suffix == ".tifxyz"
        and dest.parent.is_dir()
        and all(
            not dest.resolve().is_relative_to(p.resolve()) for p in (source, volume)
        ),
        "Unsafe destination",
    )
    require(
        from_id != to_id
        and re.fullmatch("[a-f0-9]{64}", sha256)
        and sha(transform) == sha256,
        "Wrong transform digest or direction",
    )
    volume_name(volume.name, to_id, target_um)
    fit = json.loads(transform.read_bytes())
    volume_name(fit["fixed_volume"], from_id, source_um)
    src = fingerprint(source, FILES)
    target = fingerprint(volume, HEADERS)
    if source_manifest:
        verify_source(source, source_manifest, src)
    if "moving_volume" in fit:
        volume_name(fit["moving_volume"], to_id, target_um)
    identified = "moving_volume" in fit
    for p in transform.parents:
        if re.match(r"\d{14}-to-", p.name):
            require(
                re.fullmatch(f"{to_id}-to-{from_id}-r[1-9][0-9]*", p.name),
                "Wrong registration path",
            )
            identified = True
    require(
        identified, "Keep the original registration directory to identify the target"
    )
    shape = volume_shape(volume)
    g, valid, old = read_grid(source)
    name_id = re.search(r"-on-(\d{14})-", source.name)
    declared = [old[k] for k in ("volume_id", "original_volume_id") if k in old]
    if name_id:
        declared.append(name_id[1])
    require(
        (source_manifest or declared or allow_unidentified_source)
        and all(k == from_id for k in declared),
        "Unverified source volume",
    )
    require(dest.name != old["uuid"], "Do not reuse the source UUID")
    mapped = inverse(g[valid], fit)
    require(
        np.isfinite(mapped).all() and (mapped >= 0).all() and (mapped < shape).all(),
        "Outside target volume",
    )
    g[valid] = mapped
    require((g[valid] < shape).all(), "Rounded coordinates outside target")
    meta = {
        "format": "tifxyz",
        "type": "seg",
        "uuid": dest.name,
        "bbox": bounds(g[valid]),
        "scale": [s * target_um / source_um for s in old["scale"]],
    }
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".transfer-") as tmp:
        stage = Path(tmp) / dest.name
        stage.mkdir()
        (stage / "meta.json").write_text(
            json.dumps(meta, indent=2, allow_nan=False) + "\n"
        )
        for i, name in enumerate(FILES[1:]):
            Image.fromarray(g[..., i]).save(stage / name)
        check, mask, header = read_grid(stage)
        require(
            check.tobytes() == g.tobytes()
            and np.array_equal(mask, valid)
            and header == meta,
            "Output did not round-trip",
        )
        hashes = {k: sha(stage / k) for k in FILES}
        require(
            fingerprint(source, FILES) == src
            and fingerprint(volume, HEADERS) == target
            and sha(transform) == sha256,
            "Inputs changed during transfer",
        )
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        stage.rename(dest)
    identity = (
        "manifest" if source_manifest else "declared" if declared else "unverified"
    )
    warning = "Source identity unverified. " if identity == "unverified" else ""
    return {
        "source_volume_id": from_id,
        "target_volume_id": to_id,
        "source_identity": identity,
        "source_um": source_um,
        "target_um": target_um,
        "scale": meta["scale"],
        "shape": list(valid.shape),
        "valid_nodes": int(valid.sum()),
        "missing_nodes": int((~valid).sum()),
        "transform_sha256": sha256,
        "xyz_sha256": hashlib.sha256(g.astype("<f4", copy=False).tobytes()).hexdigest(),
        "files_sha256": hashes,
        "uuid": dest.name,
        "warning": warning
        + "Geometry transfer only. No CT voxels were read. Inspect layer alignment "
        "on the target scan before use. Registration errors can persist.",
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "volume", "transform", "dest"):
        cli.add_argument(name, type=Path)
    for flag in ("from-id", "to-id", "source-um", "target-um", "sha256"):
        cli.add_argument(
            "--" + flag, required=True, type=float if flag.endswith("um") else str
        )
    group = cli.add_mutually_exclusive_group()
    group.add_argument(
        "--source-manifest", type=Path, help="Trusted source sha256sum list"
    )
    group.add_argument(
        "--allow-unidentified-source",
        action="store_true",
        help="Accept absent source identity at your own risk",
    )
    try:
        print(json.dumps(transfer(**vars(cli.parse_args())), allow_nan=False))
    except (
        ValueError,
        OSError,
        KeyError,
        TypeError,
        IndexError,
        np.linalg.LinAlgError,
    ) as exc:
        cli.error(str(exc))
