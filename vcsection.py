"""Check elastic fit, row and column continuations, and XY contours before handoff."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import vcbridge as bridge

if (HERE / "sections/prize_natural.py").is_file():
    sys.path.insert(0, str(HERE / "sections"))
import prize_natural as natural

if (HERE / "evidence/risk/prize_risk.py").is_file():
    sys.path.insert(0, str(HERE / "evidence/risk"))
from prize_risk import directional

gm = bridge.gm
LIMIT = 10.0
NOTICE = ("Direction and XY disagreements are review signals. Grazing cuts can amplify "
          "small displacements. A pass does not establish sheet identity.")


class NeedsReview(ValueError):
    def __init__(self, report):
        self.report = report
        super().__init__("Review required. The entire selection was withheld.")


def compare(a, b, mask):
    """Same integer planes and five-decimal distances as the natural atlas."""
    left, right = [natural.sections(g, mask) for g in (a, b)]
    if not left or left.keys() != right.keys():
        raise ValueError("Missing or one-sided XY sections")
    peak, focus, high = -1, None, []
    for z in sorted(left):
        d, xy = natural.separation(left[z], right[z])
        if d is None or not np.isfinite(d) or d < 0 or not np.isfinite(xy).all():
            raise ValueError("Invalid XY comparison")
        d = round(float(d), 5)
        if d > peak:
            peak, focus = d, [*np.rint(xy).astype(int).tolist(), int(z)]
        if d > LIMIT:
            high.append(int(z))
    return dict(planes=len(left), max_xy=peak, focus_xyz=focus, above_limit_z=high)


def screen(cut, mask, values, peer, status):
    """Keep overlapping holds visible. The peer cannot override a direction hold."""
    if not np.array_equal((cut == -1).all(-1), mask):
        raise ValueError("Source cut and selected hole differ")
    detail, _ = directional(cut, values, linked=True)
    holds = []
    result = dict(directional=detail, gapfill=status, blocked_by=holds)
    if detail["hold"] is not False:
        holds.append("directional")
    if peer is None or status != "pass":
        holds.append("gapfill")
    else:
        primary = cut.copy()
        primary[mask] = values
        result.update(compare(primary, peer, mask))
        if result["above_limit_z"]:
            holds.append("xy")
    if holds:
        result["blocked"] = ", ".join(holds)
    return result


def evaluate(mesh, volume, review, ids, volume_id, review_sha256):
    ids = list(ids)
    if not ids or any(type(i) is not int for i in ids) or len(set(ids)) != len(ids):
        raise ValueError("Select distinct local IDs")
    ids.sort()
    source, meta, stamp, size, _, _ = gm.inspect(mesh, volume)
    bridge.frame(volume, volume_id, meta)
    if not np.array_equal(np.float32(meta["scale"]), np.float32([0.05, 0.05])):
        raise ValueError("Gapfill comparison requires a 20-voxel grid")
    elastic = natural.spring_review.review(mesh, review, review_sha256)
    bridge.checked_export._selected(elastic, ids)
    seal = elastic["review_manifest_sha256"]
    plan = gm.verify(review)
    if plan["input"] != stamp:
        raise ValueError("Review belongs to a different CT or mesh")
    refs = natural.gf.sources()
    geometry = natural.gf._module("geometry", refs)
    reader = natural.gf._module("volume", refs)
    used = {}

    def fetch(key):
        data = (volume / "0" / key).read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        expected = (stamp["headers"]["0/.zarray"] if key == ".zarray"
                    else plan["tile_sha256"].get(key, digest))
        if used.setdefault(key, digest) != digest or digest != expected:
            raise ValueError("Gapfill CT changed during review")
        return data

    ct = reader.Zarr(volume / "0", fetch)
    results = []
    with gm.sampling():
        for i in ids:
            row = plan["rows"][i - 1]
            at = row["at"]
            fresh, values = gm.try_site(source, volume, at, size)
            if values is None or {**fresh, "id": i} != row or not fresh["accepted"]:
                raise ValueError(f"Changed CT Mend proposal at local ID {i}")
            for key in fresh["needed"]:
                if gm.mend.checksum(volume / "0" / key) != plan["tile_sha256"][key]:
                    raise ValueError("CT Mend input differs from the plan")
            box, mask = gm.mend.select(source, at)
            peer, status = natural.peer(source, box, mask, at, geometry, ct)
            rec = screen(source[box], mask, values, peer, status)
            detail = rec["directional"]
            if "local_yx" in detail:
                detail["mesh_yx"] = [sl.start + k for sl, k in zip(box, detail["local_yx"], strict=True)]
            rec.update(id=i, at=at, proposal_sha256=fresh["proposal_sha256"])
            results.append(rec)
    report = dict(
        notice=NOTICE, limit_voxels=LIMIT, review_manifest_sha256=seal, ids=ids,
        input=stamp, gapfill_revision=natural.gf.REV, gapfill_inputs_sha256=used,
        rows=results,
    )
    unchanged(report, mesh, volume, review)
    if any(row["blocked_by"] for row in results):
        raise NeedsReview(report)
    return report


def unchanged(report, mesh, volume, review):
    gm.verify(review)
    if (gm.identity(mesh, volume) != report["input"]
            or gm.mend.checksum(review / "manifest.sha256") != report["review_manifest_sha256"]
            or any(gm.mend.checksum(volume / "0" / k) != v
                   for k, v in report["gapfill_inputs_sha256"].items())):
        raise ValueError("Inputs changed during contour check")


def prepare(mesh, volume, review, dest, ids, volume_id, review_sha256=None, vc_bin=None):
    gm.outside(dest, mesh, volume, review, natural.gf.REF)
    report = evaluate(mesh, volume, review, ids, volume_id, review_sha256)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent, prefix=".vcsection-") as tmp:
        stage = Path(tmp) / "candidate"
        result = bridge.prepare(mesh, volume, review, stage, report["ids"], volume_id,
                                report["review_manifest_sha256"], vc_bin)
        original, _ = gm.read_grid(mesh)
        exported, _ = gm.read_grid(stage / result["surface"])
        if result["ids"] != report["ids"]:
            raise ValueError("Selection changed during handoff")
        for row in report["rows"]:
            box, mask = gm.mend.select(original, row["at"])
            points = exported[box][mask].astype("<f4", copy=False)
            if gm.digest(points.tobytes()) != row["proposal_sha256"]:
                raise ValueError("The exported patch differs from the contour check")
        unchanged(report, mesh, volume, review)
        record = stage / "section-check.json"
        gm.save(record, report)
        with (stage / "SHA256SUMS").open("a") as sums:
            sums.write(f"{gm.mend.checksum(record)}  {record.name}\n")
        gm.outside(dest, mesh, volume, review, natural.gf.REF)
        stage.rename(dest)
    return dict(result, sections=report["rows"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("mesh", "volume", "review", "dest"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--take", dest="ids", action="extend", type=int, nargs="+", required=True)
    parser.add_argument("--volume-id", required=True)
    parser.add_argument("--review-sha256")
    parser.add_argument("--vc-bin", type=Path)
    try:
        result = prepare(**vars(parser.parse_args()))
    except NeedsReview as exc:
        print(json.dumps(dict(ok=False, error=str(exc), notice=NOTICE, sections=exc.report["rows"]),
                         allow_nan=False), file=sys.stderr)
        return 1
    except (ValueError, TypeError, IndexError, KeyError, OSError, RuntimeError,
            subprocess.SubprocessError) as exc:
        print(json.dumps(dict(ok=False, error=str(exc))), file=sys.stderr)
        return 1
    print(json.dumps(result, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
