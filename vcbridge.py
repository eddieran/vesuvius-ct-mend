"""Create a separate, frame-bound VC3D surface after CT Mend export checks."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import uuid

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / ("kit" if (HERE / "kit").is_dir() else "entry")))
import checked_export

gm = checked_export.gm
NAMESPACE = uuid.UUID("c47ed0aa-1fee-4f96-bd01-dfd925adeb95")


def frame(volume, supplied, meta):
    """Require operator-supplied Open Data ID. A filename can veto, never infer."""
    if not re.fullmatch(r"[0-9]{14}", supplied) or not (
        volume.name.startswith(supplied + "-") and volume.name.endswith(".zarr")
    ):
        raise ValueError("Use the catalog volume ID matching the original level-0 Zarr")
    return checked_coordinates(supplied, meta)


def checked_coordinates(supplied, meta):
    if "coordinate_binding" in meta:
        raise ValueError("This bridge does not transfer coordinate bindings")
    coordinates = {"volume_uuid": supplied, "scale_factor": 1}
    nested = meta.get("coordinates", {})
    if not isinstance(nested, dict) or nested.keys() - coordinates.keys():
        raise ValueError("Unsupported source coordinates")
    for source in (nested, meta):
        for k, value in coordinates.items():
            actual = source.get(k)
            if actual is not None and (type(actual) is bool or actual != value):
                raise ValueError(f"Source coordinate conflict for {k}")
    return coordinates


def validate_changes(before, after, selected, review):
    """Reconstruct exact selected support independently of the exported count."""
    if before.shape != after.shape:
        raise ValueError("Grid dimensions changed")
    changed = np.zeros(before.shape[:2], dtype=bool)
    sites = []
    for row in selected:
        local = row["id"]
        box, mask = gm.mend.select(before, row["at"])
        if changed[box][mask].any() or int(mask.sum()) != row["nodes"]:
            raise ValueError("Duplicate or inconsistent hole")
        points = after[box][mask]
        expected = np.load(review / f"proposal-{local:03d}.npy", allow_pickle=False)
        if (points < 0).any() or points.shape != expected.shape or (
            points.tobytes() != expected.astype("f").tobytes()
        ):
            raise ValueError("Proposed patch differs from reviewed vertices")
        changed[box][mask] = True
        # Pick an actual vertex near the centroid, never an off-sheet average.
        middle = np.argmin(np.linalg.norm(points - points.mean(0), axis=1))
        pixel = np.argwhere(mask)[middle] + [s.start for s in box]
        sites.append({
            "id": local, "nodes": len(points), "grid_rc": pixel.tolist(),
            "focus_xyz": points[middle].tolist(),
            "bbox_xyz": [points.min(0).tolist(), points.max(0).tolist()],
        })
    if before[~changed].tobytes() != after[~changed].tobytes():
        raise ValueError("A vertex outside the selection changed")
    return sites


def check_surface(folder, expected, metadata):
    grid, actual = gm.read_grid(folder)
    if grid.shape != expected.shape or grid.tobytes() != expected.tobytes():
        raise ValueError("XYZ changed on readback")
    if (
        actual.get("uuid") != metadata["uuid"]
        or actual.get("coordinates") != metadata["coordinates"]
        or not np.array_equal(np.float32(actual["scale"]), np.float32(metadata["scale"]))
    ):
        raise ValueError("Identity, frame or scale changed on readback")
    frame_id = metadata["coordinates"]["volume_uuid"]
    checked_coordinates(frame_id, actual)


def object_store(bin_dir, work, surface, expected, metadata):
    """Run explicit, user-supplied official CLI tools only on a new store."""
    db = work / "review.vcobj"
    back = work / "readback.tifxyz"
    if db.exists() or db.is_symlink():
        raise FileExistsError(db)
    ingest = [
        bin_dir / "vc_object_ingest", "--db", db, "--author", "CT Mend",
        "--surface", surface, "--tag", "ct-mend-review", "--no-progress",
        "--volume-uuid", metadata["coordinates"]["volume_uuid"], "--scale-factor", "1",
    ]
    export = [
        bin_dir / "vc_object_export", "--db", db, "--uuid", metadata["uuid"],
        "--output", back, "--valid-only",
    ]
    report = subprocess.run(
        ingest, check=True, timeout=180, stdout=subprocess.PIPE, text=True
    )
    if "1 ingested, 0 problems" not in report.stdout.splitlines() or not db.is_file():
        raise ValueError("Expected exactly one clean surface ingest")
    subprocess.run(export, check=True, timeout=180, stdout=subprocess.PIPE)
    check_surface(back, expected, metadata)


def prepare(mesh, volume, review, dest, ids, volume_id, review_sha256=None, vc_bin=None):
    gm.outside(dest, mesh, volume, review)
    before, meta = gm.read_grid(mesh)
    coords = frame(volume, volume_id, meta)
    stamp = gm.identity(mesh, volume)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent, prefix=".vcbridge-") as tmp:
        work = Path(tmp) / "bundle"
        checked = checked_export.export(
            mesh, volume, review, work / "checked", ids, review_sha256
        )
        original = Path(checked.pop("output"))
        after, output = gm.read_grid(original)
        details = json.loads((original / "repair.json").read_bytes())
        if details["input"] != stamp or output["scale"] != meta["scale"]:
            raise ValueError("Source or grid scale changed")
        sites = validate_changes(before, after, details["selected"], review)
        if [s["id"] for s in sites] != checked["ids"] or (
            sum(s["nodes"] for s in sites) != checked["nodes"]
        ):
            raise ValueError("Selection or count changed")
        digest = hashlib.sha256(after.astype("<f4", copy=False).tobytes()).hexdigest()
        key = json.dumps([volume_id, after.shape, output["scale"], digest])
        uid = str(uuid.uuid5(NAMESPACE, key))
        surface = work / "surfaces" / (uid + ".tifxyz")
        surface.mkdir(parents=True)
        for axis in "xyz":
            shutil.copyfile(original / f"{axis}.tif", surface / f"{axis}.tif")
        metadata = dict(output, uuid=uid, coordinates=coords)
        gm.save(surface / "meta.json", metadata)
        check_surface(surface, after, metadata)
        if vc_bin is not None:
            object_store(vc_bin.resolve(strict=True), work, surface, after, metadata)
            check_surface(surface, after, metadata)
        if gm.identity(mesh, volume) != stamp or (
            gm.mend.checksum(review / "manifest.sha256") != checked["review_manifest_sha256"]
        ):
            raise ValueError("Inputs changed during handoff")
        result = {
            **checked, "uuid": uid, "coordinates": coords, "sites": sites,
            "surface": surface.relative_to(work).as_posix(),
            "checked": original.relative_to(work).as_posix(),
            "xyz_float32_le_sha256": digest,
            "store_roundtrip": vc_bin is not None,
        }
        gm.save(work / "review.json", result)
        with (work / "SHA256SUMS").open("x", encoding="utf-8") as sums:
            for item in sorted(work.rglob("*")):
                if item.is_file() and item != work / "SHA256SUMS":
                    sums.write(f"{gm.mend.checksum(item)}  {item.relative_to(work).as_posix()}\n")
        gm.outside(dest, mesh, volume, review)
        work.rename(dest)
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("mesh", "volume", "review", "dest"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--take", dest="ids", action="extend", type=int, nargs="+", required=True)
    cli.add_argument("--volume-id", required=True, help="Exact catalog volume ID (level 0)")
    cli.add_argument("--review-sha256")
    cli.add_argument("--vc-bin", type=Path, help="Trusted vc_object_ingest/export directory")
    try:
        result = prepare(**vars(cli.parse_args()))
    except (ValueError, TypeError, IndexError, KeyError, OSError, RuntimeError,
            subprocess.SubprocessError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}), file=sys.stderr)
        return 1
    print(json.dumps(result, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
