"""Replay three real PHerc. 814 gaps. An export is never implicit."""

import argparse
import json
import re
from pathlib import Path

import grid_gallery
import grid_mend as gm
import grid_review
from sources import BUCKET, CACHE, ROOT, prepare

DOC = ROOT / "docs/registered"


def inputs(online):
    spec = json.loads((DOC / "demo.json").read_text())
    mesh, volume = spec["mesh"], spec["volume"]
    lock = DOC / "demo.sha256"
    keys = [s.split("  ", 1)[1] for s in lock.read_text().splitlines()]
    fixed = {mesh + "/" + name for name in ("x.tif", "y.tif", "z.tif", "meta.json")}
    fixed |= {volume + "/.zattrs", volume + "/0/.zarray"}
    if (
        len(keys) != 46
        or not fixed.issubset(keys)
        or not all(
            re.fullmatch(r"PHerc0814/[A-Za-z0-9/._-]+", k)
            and ".." not in k
            and "//" not in k
            and (k in fixed or re.fullmatch(re.escape(volume) + r"/0/\d+/\d+/\d+", k))
            and (CACHE / k).resolve().is_relative_to(CACHE.resolve())
            for k in keys
        )
    ):
        raise ValueError("Unexpected PHerc. 814 demo input list")
    prepare([(k, BUCKET + k, 2**21) for k in keys], lock, online)
    return spec, CACHE / mesh, CACHE / volume


def demo(out, online=False, example_export=False):
    gm.outside(out, CACHE, DOC)
    spec, mesh, volume = inputs(online)
    sites = spec["sites"]
    report = gm.plan(mesh, volume, out / "review", [s["at"] for s in sites])
    for expect, row in zip(sites, report["rows"], strict=True):
        if any(
            expect[k] != row[k] for k in ("at", "nodes", "accepted", "proposal_sha256")
        ):
            raise ValueError(
                f"Result differs at site {expect['id']}. Check dependencies and platform."
            )
        print(
            f"Demo {row['id']} = source {expect['id']:02d}, {row['nodes']} nodes, "
            + ("reviewable" if row["accepted"] else "refused")
        )
    grid_gallery.build(mesh, volume, out / "review", out / "inspect")
    data = json.loads((out / "inspect/evidence.json").read_text())
    if any(r["known"] != [193**2] * 3 for r in data["rows"]):
        raise ValueError("Incomplete display context")
    if [r["id"] for r in data["rows"] if (r["elastic"] or {}).get("warn")] != [2]:
        raise ValueError("Elastic disagreement changed")
    print("Demo 2 on elastic hold. Only demo 3 is selectable.")
    if example_export:
        print(
            "Test export only",
            grid_review.export(mesh, volume, out / "review", out / "test", [3]),
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path, help="New folder outside inputs")
    cli.add_argument(
        "--online",
        action="store_true",
        help="Download missing pinned inputs from public S3",
    )
    cli.add_argument(
        "--example-export",
        action="store_true",
        help="Write a disposable test grid with demo 3 only",
    )
    demo(**vars(cli.parse_args()))
