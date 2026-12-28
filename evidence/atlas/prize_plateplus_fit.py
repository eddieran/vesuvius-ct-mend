"""Learn on the previous ATLAS trials, never on the five new dense families."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from prize_plateplus import GEOM, design, fit, improve
from prize_sites import digest, safe

BASE = Path(__file__).resolve().parent
OUT = BASE / "outputs/qa/plateplus01"
DEV = [OUT.with_name(x) for x in ("atlas01", "atlas02")]
TEST = {"PHerc0009B", "PHerc0306B", "PHerc0800", "PHerc0814", "PHerc0841"}


def read(path):
    return json.loads(path.read_text())


@lru_cache(maxsize=8)
def chart(root, name):
    p = root / "charts" / (name + ".npy")
    if digest(p) != read(root / "charts.json")[p.name]:
        raise ValueError("chart changed")
    return np.load(p, allow_pickle=False)


def target(root, row, mask):
    ref = chart(root, row["chart"])
    x, y = row["x"], row["y"]
    patch = ref[y - 6 : y + 7, x - 6 : x + 7]
    m = mask[..., 0] < 0
    if not np.array_equal(patch[~m], mask[~m]) or patch.min() < 0:
        raise ValueError("inconsistent source")
    return patch[m].astype(float)


def checked(root):
    for key in ["sites.json", "ct.json", "charts.json"]:
        if digest(root / key) != read(root / "lock.json")[key]:
            raise ValueError("ledger changed")
    job = root / "job"
    if root == DEV[0]:
        pins = [r["input"] for r in read(root / "gate.json")["rows"]]
        job_hash = read(root / "lock.json")["isolated"]["jobs.json"]
    else:
        desc = read(root / "freeze.json")
        if desc["lock"] != digest(root / "lock.json"):
            raise ValueError("lock changed")
        pins = [v for k, v in sorted(desc["predict"].items())]
        job_hash = read(root / "lock.json")["jobs.json"]
    if digest(job / "jobs.json") != job_hash:
        raise ValueError("job changed")
    sites = read(root / "sites.json")
    for i, (r, j, h) in enumerate(
        zip(sites, read(job / "jobs.json"), pins, strict=True)
    ):
        p = job / f"pred/{i:04}.json"
        if r["id"] != i + 1 or digest(p) != h or digest(job / j["mask"]) != r["sha"]:
            raise ValueError("prediction changed")
        yield r, j, read(p)


@lru_cache(maxsize=8)
def tile(path):
    if digest(path) != path.name:
        raise ValueError("tile changed")
    return np.memmap(path, "u1", mode="r", shape=(128,) * 3)


def data():
    groups = []
    for d in DEV:
        for r, j, raw in checked(d):
            if r["scroll"][:9] in {s[:9] for s in TEST}:
                raise ValueError("test object in development")
            a = np.load(d / "job" / j["mask"])
            xyz = raw["xyz"]
            pred = {k: np.asarray(xyz[k]) for k in ("plate", "mend")}
            pred["blend"] = 0.9 * pred["plate"] + 0.1 * pred["mend"]
            x = design(a, xyz, tile(d / "job" / j["tile"]), j["origin"])
            g = target(d, r, a)
            groups.append((r, x, g, pred))
    return groups


def train(group, limit=2 * GEOM + 4):
    x = np.concatenate([x[..., :limit] for r, x, g, p in group])
    y = np.concatenate([g - p["plate"] for r, x, g, p in group])
    return fit(x, y)


def aggregate(rows, keys=None):
    if not rows:
        raise ValueError("empty evaluation")
    if keys is None:
        keys = list(rows[0]["ss"])
    n = sum(r["n"] for r in rows)
    scores = {}
    for k in keys:
        scores[k] = dict(
            rmse=(sum(r["ss"][k] for r in rows) / n) ** 0.5,
            peak=max(r["peak"][k] for r in rows),
            wins_vs_plate=sum(r["ss"][k] < r["ss"]["plate"] for r in rows),
            above_voxel=sum(r["peak"][k] > r["um"] for r in rows),
        )
    return dict(sites=len(rows), nodes=n, methods=scores)


def score(r, pred, g):
    row = dict(
        id=r["id"],
        scroll=r["scroll"],
        um=r["um"],
        band=r["band"],
        n=len(g),
        ss={},
        peak={},
    )
    for k, p in pred.items():
        p = np.asarray(p)
        if g.shape != p.shape or not np.isfinite(p).all() or p.min() < 0:
            raise ValueError("bad prediction")
        d = np.linalg.norm((p - g) * r["um"], axis=1)
        row["ss"][k] = float(d @ d)
        row["peak"][k] = float(d.max())
    return row


def dev():
    group = data()
    families = sorted({r["scroll"] for r, *_ in group})
    if len(group) != 900 or len({f[:9] for f in families}) != 15:
        raise ValueError("missing development family")
    rows = []
    for family in families:
        others = [q for q in group if q[0]["scroll"] != family]
        if len(others) != 840:
            raise ValueError("unexpected family size")
        weights = train(others)
        geom = train(others, GEOM * 2)
        for r, x, g, p in group:
            if r["scroll"] == family:
                res = dict(
                    p,
                    plus=improve(p["plate"], x, weights),
                    geom=improve(p["plate"], x, geom),
                )
                rows.append(score(r, res, g))
    first = {r["scroll"] for r, *_ in group[:600]}
    second = set(families) - first
    summary = {
        k: aggregate([r for r in rows if r["scroll"] in ids])
        for k, ids in [("first", first), ("second", second), ("all", families)]
    }
    summary["by_family"] = {
        f: aggregate([r for r in rows if r["scroll"] == f]) for f in families
    }
    model = dict(
        families=families,
        plus=train(group).tolist(),
        geom=train(group, GEOM * 2).tolist(),
    )
    return model, dict(summary=summary, rows=rows)


if __name__ == "__main__":
    model, report = dev()
    safe(OUT / "weights.json", model)
    safe(OUT / "development.json", report)
    print(model)
    for k in ("first", "second", "all"):
        print(k, report["summary"][k])
