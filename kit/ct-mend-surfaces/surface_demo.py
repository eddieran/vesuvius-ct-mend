"""Reproduce two paired surface and scan panels using only public inputs."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import spring_review  # isort: skip

import gapfill_reference as gf
import grid_gallery as gg
from fiber_links import boundaries, lines
from fiber_surface import HEIGHTS, PITCH, RADIUS, areas, centers, surface
from sources import BUCKET, CACHE, prepare, sha

gm = gg.gm
DOC = HERE / "docs/fiber"
PLAN = "2f88e4621cad8e7b3d5dacd97e5df583bfda5dd04bd5aa5acd1b8410793a14c0"


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def inputs(spec, online):
    lock = DOC / (spec["name"] + ".sha256")
    require(sha(lock) == spec["lock"], "Unexpected source list")
    names = [s.split("  ", 1)[1] for s in lock.read_text().splitlines()]
    require(len(set(names)) == len(names) == spec["count"], "Unexpected key count")
    for k in names:
        require(
            (CACHE / k).resolve().is_relative_to(CACHE.resolve()), "Outside input root"
        )
        if (CACHE / k).exists():
            require(
                (CACHE / k).is_file() and not (CACHE / k).is_symlink(),
                "Unexpected file",
            )
    prepare([(k, BUCKET + k, 2**21) for k in names], lock, online)
    require(
        sum((CACHE / k).stat().st_size for k in names) == spec["size"], "Input sizes"
    )
    return set(names)


def render(values, window, path):
    lo, hi = window
    require(np.isfinite(values).all() and hi > lo, "Invalid CT window or missing CT")
    pixels = np.rint(np.clip((values - lo) * (255.0 / (hi - lo)), 0, 255)).astype("u1")
    Image.fromarray(pixels).save(path)


def paired(spec, folder, modules, keys):
    geometry, volume = modules
    mesh, vol = CACHE / spec["mesh"], CACHE / spec["volume"]
    source, _, _, size, step, sep = gm.inspect(mesh, vol)
    plan = folder / "review"
    report = gm.plan(mesh, vol, plan, [s["at"] for s in spec["sites"]])
    checks = spring_review.review(mesh, plan)
    tags = np.zeros(source.shape[:2], np.uint8)
    grids = {m: source.astype(float) for m in ("mend", "gapfill")}
    prefix = spec["volume"] + "/0/"

    def fetch(key):
        require(prefix + key in keys, "Unpinned CT")
        return (vol / "0" / key).read_bytes()

    for target, r, a in zip(spec["sites"], report["rows"], checks["rows"], strict=True):
        require(
            r["accepted"]
            and all(r[k] == target[k] for k in ("at", "nodes", "proposal_sha256")),
            "Changed 2.1 result",
        )
        require((a["status"] == "inspect") == target["alert"], "Changed warning")
        require(all(prefix + k in keys for k in r["needed"]), "Unpinned solver tile")
        sl, mask = gm.mend.select(source, r["at"])
        require(not tags[sl][mask].any(), "Repeated gap")
        tags[sl][mask] = target["id"]
        grids["mend"][sl][mask] = np.load(
            plan / f"proposal-{r['id']:03}.npy", allow_pickle=False
        )
        block, hole = geometry.window(source, *r["at"])
        require(
            np.array_equal(hole, np.pad(mask, 2))
            and np.array_equal(tags[block] == target["id"], hole),
            "Wrong comparison site",
        )
        prop = geometry.propose(
            source[block].copy(), hole, volume.Zarr(vol / "0", fetch)
        )
        prop.check()
        require(
            target["gapfill"]
            and gm.digest(prop.grid[hole].tobytes()) == target["gf_sha256"],
            "Changed comparator",
        )
        grids["gapfill"][block][hole] = prop.grid[hole]
    crop = tuple(slice(i, i + spec["side"]) for i in spec["origin"])
    require(
        np.array_equal(tags[crop] > 0, gm.mend.invalid(source[crop]))
        and np.count_nonzero(tags) == np.count_nonzero(tags[crop]),
        "Wrong footprint",
    )
    return (
        {k: v[crop].copy() for k, v in grids.items()},
        tags[crop].copy(),
        checks,
        size,
        step,
        sep,
    )


def panel(spec, folder, modules, online):
    keys = inputs(spec, online)
    grids, tags, checks, size, step, sep = paired(spec, folder, modules, keys)
    vol = CACHE / spec["volume"]
    tile = gm.TileSupport(vol, np.zeros(3, dtype=int), size)
    view = gg.Sections(vol, size, step, sep, {"tile_sha256": {}, "missing": []})
    data = {k: spec[k] for k in ("name", "micron", "side", "origin")}
    data.update(
        paths=boundaries(tags), areas={}, sites=[], ids=[s["id"] for s in spec["sites"]]
    )
    for name, grid in grids.items():
        xyz, _ = surface(grid)
        values = tile.sample(
            xyz[..., ::-1].transpose(2, 0, 1), order=1, output=np.float32
        )
        render(values, spec["window"], folder / (name + "-1.png"))
        data["areas"][name] = areas(grid, tags, spec["micron"])
    pivots = centers(grids["mend"], tags)
    for target, a in zip(spec["sites"], checks["rows"], strict=True):
        i = target["id"]
        center = pivots[str(i)]
        locs = np.argwhere(tags == i)
        j = locs[np.argmin(np.linalg.norm(locs - locs.mean(0), axis=1))]
        row = {k: target[k] for k in ("nodes", "id", "alert", "gapfill", "window")}
        row.update(
            xyz=center,
            elastic_peak=a["elastic"]["peak"],
            gapfill_reason="",
            uv=(j[::-1] * PITCH).tolist(),
            box=[(v[::-1] * PITCH).tolist() for v in (locs.min(0), locs.max(0))],
            lines={
                m: [lines(g, tags, center, h) for h in HEIGHTS]
                for m, g in grids.items()
            },
        )
        data["sites"].append(row)
        for level, h in enumerate(HEIGHTS):
            pos = [center[0], center[1], center[2] + h]
            image = view.plane(pos, RADIUS, gg.PLANES[0])
            require(np.isfinite(image).all(), "Missing XY")
            render(
                image.astype("u1"), target["window"], folder / f"xy-{i:02}-{level}.png"
            )
    require(
        all(spec["volume"] + "/0/" + k in keys for k in tile.needed | set(view.seen)),
        "Unexpected CT chunk",
    )
    gm.save(folder / "inspection.json", data)
    print(
        spec["name"],
        "verified sites",
        data["ids"],
        "alerts",
        [s["id"] for s in data["sites"] if s["alert"]],
    )
    return data


def run(out, online=False):
    gm.outside(out, CACHE, gf.REF, DOC)
    require(sha(DOC / "replay.json") == PLAN, "Unexpected configuration")
    spec = json.loads((DOC / "replay.json").read_text())
    template = (HERE / "entry/compare-surfaces.html").read_text()
    require(template.count("@@DATA@@") == 1, "Template")
    reference = gf.sources(online)
    modules = [gf._module(k, reference) for k in ("geometry", "volume")]
    out.mkdir(parents=True)
    data = [panel(w, out / f"{i:02}", modules, online) for i, w in enumerate(spec, 1)]
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace(
        "<", "\\u003c"
    )
    (out / "index.html").write_text(template.replace("@@DATA@@", payload))
    print("Open", out / "index.html")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path, help="New destination directory")
    cli.add_argument(
        "--online",
        action="store_true",
        help="Allow pinned public CT and upstream Gapfill downloads",
    )
    run(**vars(cli.parse_args()))
