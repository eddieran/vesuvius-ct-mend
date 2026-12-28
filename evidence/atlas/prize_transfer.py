"""One follow-up on five untouched ATLAS identifiers. No changes to original jobs."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import prize_sites as sites
from prize_sites import ROOT as FIRST
from prize_sites import digest, safe

BASE = Path(__file__).resolve().parent
ROOT = FIRST.with_name("atlas02")
BATCH = {3: ["0175A"], 13: ["0846B"], 17: ["1451"], 6: ["0483A", "0490B"]}


def inputs():
    import prize_charts
    import prize_source

    ROOT.mkdir(parents=True, exist_ok=True)
    for k in ["catalog.json", "idx", "shards.json"]:
        dst = ROOT / k
        if not dst.exists():
            dst.symlink_to(FIRST / k)
        if not dst.samefile(FIRST / k):
            raise ValueError("different index")
    prize_charts.ROOT = ROOT
    with ThreadPoolExecutor(5) as pool:
        prize_charts.pool = pool
        for i, keys in BATCH.items():
            prize_charts.grids(i, keys)
    sites.ROOT = ROOT
    found = sites.plan()
    if len(found) != 300:
        raise ValueError("incomplete group")
    (ROOT / "masked").mkdir(exist_ok=True)
    for o, g in found:
        p = ROOT / f"masked/{o['id']:04}.npy"
        if not p.exists():
            with p.open("xb") as f:
                np.save(f, g, allow_pickle=False)
        if not np.array_equal(g, np.load(p)):
            raise ValueError("changed mask")
        o["sha"] = digest(p)
    safe(
        ROOT / "charts.json",
        {p.name: digest(p) for p in (ROOT / "charts").glob("*.npy")},
    )
    safe(ROOT / "sites.json", [o for o, g in found])
    urls = sorted({o["scan"] + "/" + o["block"] for o, g in found})
    if len(urls) > 70:
        raise ValueError("download budget")
    keys = {o["scan"] for o, g in found}
    if {k.split("/")[0][5:] for k in keys} != {n for v in BATCH.values() for n in v}:
        raise ValueError("family")

    def get(k):
        import re

        if not re.fullmatch(
            r"PHerc[0-9]{4}[AB]?/volumes/[0-9.-]+um-[0-9.]+m-[0-9]+keV-masked\.zarr/0/(?:\.zarray|[0-9]+/[0-9]+/[0-9]+)",
            k,
        ):
            raise ValueError(k)
        b = prize_source.download(sites.AWS + k, ROOT / "ct" / k, limit=128**3)
        if k.endswith(".zarray"):
            m = json.loads(b)
            if (
                m["dtype"] != "|u1"
                or m["order"] != "C"
                or m.get("dimension_separator") != "/"
                or m["chunks"] != [128] * 3
                or m["compressor"]
                or m["filters"]
                or m["zarr_format"] != 2
            ):
                raise ValueError(m)
        elif len(b) != 128**3:
            raise ValueError("short tile")
        return k, digest(ROOT / "ct" / k)

    with ThreadPoolExecutor(5) as pool:
        rec = dict(pool.map(get, sorted(k + "/.zarray" for k in keys)))
        for url in urls:
            scan, z, _, _ = url.rsplit("/", 3)
            # The five supplementary scans are outside the 13 reserved volumes.
            # Check bounds, keeping the dataset's per-row eligibility constraint.
            if (
                int(z) * 128
                >= json.loads((ROOT / "ct" / scan / ".zarray").read_text())["shape"][0]
            ):
                raise ValueError("outside volume")
        rec.update(pool.map(get, urls))
    safe(ROOT / "ct.json", rec)
    print("tiles", len(urls))


def blend(plate, mend):
    a, b = map(lambda x: np.asarray(x, dtype=float), (plate, mend))
    if (
        a.shape != b.shape
        or a.ndim != 2
        or a.shape[1] != 3
        or not len(a)
        or not np.isfinite([a, b]).all()
        or min(a.min(), b.min()) < 0
    ):
        raise ValueError("invalid estimate")
    return a * 0.9 + b * 0.1


if __name__ == "__main__":
    inputs()
