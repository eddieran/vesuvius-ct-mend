"""Make masked windows with disjoint support. Plan with the visible collar only."""

import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent / "outputs/qa/atlas01"
PREFIX = "https://vesuvius-challenge-open-data.s3.amazonaws.com/"
AWS = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"


def digest(f):
    with open(f, "rb") as s:
        return hashlib.file_digest(s, "sha256").hexdigest()


def safe(path, value):
    raw = (json.dumps(value, sort_keys=True, indent=1, allow_nan=False) + "\n").encode()
    if path.exists():
        if raw != path.read_bytes():
            raise ValueError(f"changed {path}")
    else:
        with path.open("xb") as s:
            s.write(raw)


def windows(g):
    for y in range(6, len(g) - 6, 13):
        for x in range(6, g.shape[1] - 6, 13):
            a = g[y - 6 : y + 7, x - 6 : x + 7].copy()
            if not (a >= 0).all():
                continue
            r = 1 + (x // 13 + y // 13) % 2
            a[6 - r : 7 + r, 6 - r : 7 + r] = -1
            ring = a[a[..., 0] >= 0].astype(float)
            low = ring.min(0)
            high = ring.max(0)
            idx = (low // 128).astype(int)
            if min(low - 128 * idx) < 6 or max(high - 128 * idx) > 121:
                continue
            # Non-collinear adjacent visible edges on the intact outer two rings.
            u = a[1:-1, 2:] - a[1:-1, :-2]
            v = a[2:, 1:-1] - a[:-2, 1:-1]
            s = np.cross(u, v)
            frame = np.max(abs(np.mgrid[-5:6, -5:6]), axis=0) >= 4
            n = s[frame].astype(float)
            length = np.linalg.norm(n, axis=-1)
            if min(length) < 1e-6:
                continue
            n /= length[:, None]
            bend = float(1 - np.linalg.norm(n.mean(0)))
            yield (
                dict(y=y, x=x, r=r, bend=bend, block="/".join(map(str, idx[::-1]))),
                a,
                low,
                high,
            )


def plan():
    cat = json.loads((ROOT / "catalog.json").read_text())
    groups = defaultdict(list)
    for path in sorted((ROOT / "charts").glob("*.npy")):
        i, j = map(int, path.stem.split("-"))
        row = cat[i][j]
        assert row["3DINK_PRIZE_ALLOWED"]
        name = row["scroll"]
        assert row["scan"].startswith(PREFIX + name + "/volumes/")
        for info, a, low, high in windows(np.load(path, allow_pickle=False)):
            groups[name].append(
                (
                    dict(
                        **info,
                        chart=path.stem,
                        scroll=name,
                        um=row["voxel_um"],
                        scan=row["scan"].removeprefix(PREFIX),
                    ),
                    a,
                    low,
                    high,
                )
            )
    chosen = []
    for k, items in sorted(groups.items()):
        counts = Counter(o["block"] for o, *_ in items)
        order = {b: i for i, (b, _) in enumerate(counts.most_common())}
        found = []
        for o, a, l, h in sorted(items, key=lambda t: order[t[0]["block"]]):
            if any(
                o["chart"] != p["chart"] and (l <= r + 2).all() and (q <= h + 2).all()
                for p, _, q, r in found
            ):
                continue
            found.append((o, a, l, h))
            if len(found) >= 100:
                break
        print(k, len(found), len(set(x[0]["block"] for x in found)))
        if len(found) < 60:
            continue
        found.sort(key=lambda x: x[0]["bend"])
        for band, group in enumerate(np.array_split(np.arange(len(found)), 3)):
            for i in np.rint(np.linspace(group[0], group[-1], 20)).astype(int):
                o, a, _, _ = found[i]
                chosen.append((dict(o, band=band, id=len(chosen) + 1), a))
    return chosen


def make():
    sites = plan()
    if len(sites) != 600:
        raise ValueError("incomplete inventory")
    masked = ROOT / "masked"
    masked.mkdir(exist_ok=True)
    for o, a in sites:
        f = masked / f"{o['id']:04}.npy"
        if not f.exists():
            with f.open("xb") as fp:
                np.save(fp, a, allow_pickle=False)
        if not np.array_equal(np.load(f), a):
            raise ValueError("changed input")
        o["sha"] = digest(f)
    safe(ROOT / "sites.json", [o for o, a in sites])
    safe(
        ROOT / "charts.json",
        {f.name: digest(f) for f in (ROOT / "charts").glob("*.npy")},
    )
    print(len(sites), len(set((o["scroll"], o["block"]) for o, a in sites)))


def fetch():
    from prize_source import ThreadPoolExecutor, download

    paths = sorted(
        {(r["scan"], r["block"]) for r in json.loads((ROOT / "sites.json").read_text())}
    )
    if len(paths) > 185:
        raise ValueError("tile limit")

    def get(path):
        k, b = path
        if not re.fullmatch(
            r"PHerc[0-9]{4}/volumes/[0-9.-]+um-[0-9.]+m-[0-9]+keV-masked.zarr/0", k
        ) or not re.fullmatch("[0-9]+/[0-9]+/[0-9]+|[.]zarray", b):
            raise ValueError(k)
        rel = k + "/" + b
        data = download(AWS + rel, ROOT / "ct" / rel, limit=128**3)
        if b == ".zarray":
            d = json.loads(data)
            if (
                d["dtype"],
                d["order"],
                d["dimension_separator"],
                d["chunks"],
                d["compressor"],
                d["zarr_format"],
            ) != ("|u1", "C", "/", [128] * 3, None, 2) or d.get("filters"):
                raise ValueError(d)
        elif len(data) != 128**3:
            raise ValueError("bad length")
        return rel, hashlib.sha256(data).hexdigest()

    with ThreadPoolExecutor(6) as pool:
        rec = dict(pool.map(get, sorted({(k, ".zarray") for k, _ in paths})))
        for k, b in paths:
            z = int(b.split("/")[0])
            if (z + 1) * 128 > 2 * json.loads(
                (ROOT / "ct" / k / ".zarray").read_text()
            )["shape"][0] // 3:
                raise ValueError("reserved z tile")
        rec.update(pool.map(get, paths))
    safe(ROOT / "ct.json", rec)
    print("validated CT", len(rec))


if __name__ == "__main__":
    {"prepare": make, "fetch": fetch}[sys.argv[1]]()
