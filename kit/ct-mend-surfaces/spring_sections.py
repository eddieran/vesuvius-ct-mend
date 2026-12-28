"""Offline PHerc. 814 overlays on the three archived planes. Reads no CT."""

import argparse
import json
from pathlib import Path

import numpy as np

import grid_gallery as gallery
import spring_review

gm = gallery.gm
ROOT = Path(__file__).resolve().parent / "outputs"
BASE = ROOT / "registered-ct/predictions/814"
EVIDENCE = ROOT / "registered-view/evidence.json"
SEAL = "03df1807277b81acff96155e19c1a5531c1b2e504bf98ece02227775faf6ccd6"
IDS = (7, 11, 16)
COLORS = {"spring": "#db72ff", "candidate": "#ff923f"}


def fit(surface, mask, recorded):
    """Recompute the fit independently of the summary, using the archived float32 seed."""
    if surface.dtype != np.dtype("<f4") or gm.mend.invalid(surface).any():
        raise ValueError("Expected complete float32 patch")
    legacy = spring_review.legacy
    if legacy.assess(surface, mask) != recorded:
        raise ValueError("Changed recorded compression or legacy comparison")
    cut = surface.copy()
    cut[mask] = -1
    seed = legacy.fold_mend.direction_prior(cut).astype("f")
    other, ok = legacy.strain_mend.relaxed(seed, mask)
    result = spring_review.assess(surface, mask)
    peak = float(np.linalg.norm((other - surface)[mask], axis=1).max())
    if (
        not np.array_equal(other[~mask], surface[~mask])
        or not np.isfinite(other).all()
        or result["converged"] != ok
        or result["peak"] != peak
        or result["compression"] != recorded["compression"]
        or result["warn"] != (not ok or peak > 10)
    ):
        raise ValueError("Elastic comparison differs from spring_review")
    return other, result


def lines(grid, mask, axes, center, radius):
    """Exactly the pixel-center convention of grid_gallery.overlay, no rounding to pixels."""
    offset = np.asarray(center)[list(axes[:2])] - radius - 0.5
    hits = gallery.segments(grid, mask, axes, center[axes[2]])
    return [
        (np.array([p, q]) - offset) * gallery.SIDE / (2 * radius + 1)
        for touched, p, q in hits
        if touched
    ]


def svg(edges, color):
    side = gallery.SIDE
    path = "".join(f"M{x:.6f} {y:.6f}L{u:.6f} {v:.6f}" for (x, y), (u, v) in edges)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{side}" height="{side}" '
        f'viewBox="0 0 {side} {side}" overflow="hidden" fill="none" stroke-linecap="round">\n'
        f'<path d="{path}" stroke="#241331" stroke-width="6"/>\n'
        f'<path d="{path}" stroke="{color}" stroke-width="3.5"/>\n'
        "</svg>\n"
    )


def collect():
    """Return serializable summary and standalone SVG text, without creating files."""
    source = BASE / "input.tifxyz"
    folder = BASE / "review"
    raw = EVIDENCE.read_bytes()
    doc = json.loads(raw)
    if (
        gm.digest(raw) != SEAL
        or gm.mend.checksum(folder / "manifest.sha256") != doc["review"]
    ):
        raise ValueError("Changed gallery or review seal")
    report = gm.verify(folder)
    stamp = report["input"]
    if (
        stamp["source"] != spring_review._source(source)
        or stamp["volume"] != doc["volume"]
        or stamp["method"] != doc["method"]
        or gallery.SIDE != 800
    ):
        raise ValueError("Unexpected source")
    grid, _ = gm.read_grid(source)
    (inspection,) = (BASE / "inspection").glob("*.tifxyz")
    merged, _ = gm.read_grid(inspection)
    drawings, rows = {}, []
    for i in IDS:
        row, archived = report["rows"][i - 1], doc["rows"][i - 1]
        if (
            row["id"] != i
            or not row["accepted"]
            or archived["radius"] != 96
            or any(row[k] != archived[k] for k in ("id", "at", "nodes", "accepted"))
        ):
            raise ValueError("Changed registration")
        # The sealed local crop bounds suffice here. No scan header or image is opened.
        surface, mask, center, loc, _ = gallery.patch(
            grid, folder, row, np.array(row["bounds"][1])
        )
        sl, _ = gm.mend.select(grid, row["at"])
        if (
            center.tolist() != archived["center"]
            or loc != archived["pivot"]
            or gm.digest(merged[sl][mask].tobytes()) != row["proposal_sha256"]
            or not np.array_equal(surface[mask], merged[sl][mask])
        ):
            raise ValueError("Changed candidate or plane")
        other, result = fit(surface, mask, archived["elastic"])
        planes = {}
        for name, axes in zip(("XY", "XZ", "YZ"), gallery.PLANES, strict=True):
            layer = planes[name] = {"level": int(center[axes[2]])}
            for k, data in (("spring", other), ("candidate", surface)):
                edges = lines(data, mask, axes, center, archived["radius"])
                suffix = "" if k == "spring" else "-candidate"
                filename = f"{i:02}-{name}{suffix}.svg"
                drawings[filename] = svg(edges, COLORS[k])
                layer[k] = filename
                layer[k + "_segments"] = len(edges)
        detail = {k: archived[k] for k in ("id", "nodes", "center", "pivot", "radius")}
        rows.append(
            dict(
                **detail,
                **result,
                planes=planes,
                proposal_sha256=row["proposal_sha256"],
            )
        )
    return {
        "rows": rows,
        "side": gallery.SIDE,
        "colors": COLORS,
        "evidence_sha256": SEAL,
        "review_sha256": doc["review"],
        "subject": doc["subject"],
    }, drawings


def build(out):
    out = Path(out)
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    summary, drawings = collect()
    out.mkdir(parents=True)
    for filename, text in drawings.items():
        (out / filename).write_bytes(text.encode("ascii"))
    gm.save(out / "sections.json", summary)
    manifest = "".join(
        f"{gm.mend.checksum(p)}  {p.name}\n" for p in sorted(out.iterdir())
    )
    (out / "manifest.sha256").write_bytes(manifest.encode("ascii"))
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    for site in build(args.out)["rows"]:
        print(site["id"], site["compression"], site["peak"], site["warn"])
    print(gm.mend.checksum(args.out / "manifest.sha256"))
