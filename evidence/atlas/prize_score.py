"""Score only sealed jobs. Publish squared sums, decisions and peaks, never coordinates."""

import argparse
from collections import Counter

import numpy as np

from prize_gate import gate
from prize_run import CODE, load, stage
from prize_sites import ROOT, digest, safe


def aggregate(rows, names):
    rows = [r for r in rows if all(n in r["ss"] for n in names)]
    points = sum(r["nodes"] for r in rows)
    if not points:
        return dict(n=0, points=0)
    return dict(
        n=len(rows),
        points=points,
        rmse={n: (sum(r["ss"][n] for r in rows) / points) ** 0.5 for n in names},
        peak={n: max(r["peak"][n] for r in rows) for n in names},
    )


def summary(rows):
    names = ["mend", "plate", "dense", "gapfill"]
    if any("vc" in r["ss"] for r in rows):
        names.append("vc")
    common = [r for r in rows if all(n in r["ss"] for n in names)]
    groups = sorted({r["scroll"] for r in rows})
    result = {
        "numeric": aggregate(rows, names),
        "accepted": aggregate([r for r in rows if r["base"] and r["gapfill"]], names),
        "screened": aggregate([r for r in rows if r["spring"] and r["gapfill"]], names),
        "scrolls": {
            k: aggregate([r for r in common if r["scroll"] == k], names) for k in groups
        },
        "bend": [
            aggregate([r for r in common if r["band"] == k], names) for k in range(3)
        ],
        "bands": [
            [
                min(r["bend"] for r in rows if r["band"] == k),
                max(r["bend"] for r in rows if r["band"] == k),
            ]
            for k in range(3)
        ],
        "by_size": {
            str(k): aggregate([r for r in common if r["nodes"] == k], names)
            for k in (9, 25)
        },
        "coverage": {n: sum(n in r["ss"] for r in rows) for n in names},
        "pair": {n: aggregate(rows, ["mend", n]) for n in names if n != "mend"},
        "wins": {
            n: sum(r["ss"]["mend"] < r["ss"][n] for r in common)
            for n in names
            if n != "mend"
        },
        "scroll_wins": {},
        "gates": {},
    }
    for n in names:
        result["scroll_wins"][n] = sum(
            t["rmse"]["mend"] < t["rmse"][n]
            for t in result["scrolls"].values()
            if t["n"]
        )
    for rule in ["base", "spring", "extra", "gapfill"]:
        sub = [r for r in rows if r[rule]]
        key = "gapfill" if rule == "gapfill" else "mend"
        result["gates"][rule] = dict(
            **aggregate(sub, [key]),
            over_half_pitch=sum(r["peak"][key] > r["um"] for r in sub),
        )
    return result


def score(no_vc=False):
    stage()
    gate()
    extra = load(ROOT / "gate.json")["rows"]
    sites = load(ROOT / "sites.json")
    if not no_vc:
        frozen = load(ROOT / "freeze.json")
        assert frozen["lock"] == digest(ROOT / "lock.json") and frozen["vc"] == digest(
            CODE / "vc.json"
        )
        vc = load(CODE / "vc.json")
    hashes = load(ROOT / "charts.json")
    for k, h in hashes.items():
        if digest(ROOT / "charts" / k) != h:
            raise ValueError("modified reference")
    assert len(extra) == len(sites) == 600 and len(hashes) == 30
    assert all(x == 60 for x in Counter(r["scroll"] for r in sites).values())
    res = []
    for i, (s, add) in enumerate(zip(sites, extra, strict=True)):
        fp = CODE / f"pred/{i:04}.json"
        if digest(fp) != add["input"] or s["sha"] != add["mask"]:
            raise ValueError("input drift")
        if not no_vc and digest(fp) != frozen["pred"][fp.name]:
            raise ValueError("prediction drift")
        ref = np.load(ROOT / "charts" / (s["chart"] + ".npy"), allow_pickle=False)
        y, x = s["y"], s["x"]
        target = ref[y - 6 : y + 7, x - 6 : x + 7]
        cut = np.load(ROOT / f"masked/{i + 1:04}.npy", allow_pickle=False)
        m = cut[..., 0] < 0
        assert np.array_equal(cut[~m], target[~m]) and np.all(cut[m] == -1)
        assert np.all(target >= 0) and int(m.sum()) == (2 * s["r"] + 1) ** 2
        data = load(fp)
        meta = data["info"]
        pred = data["xyz"]
        if not no_vc and vc[i] is not None:
            pred["vc"] = vc[i]
        a = bool(meta.get("base"))
        b = a and not meta["warn"]
        row = {
            k: s[k] for k in ["id", "scroll", "band", "bend", "um", "chart", "y", "x"]
        }
        row.update(
            nodes=int(m.sum()),
            ss={},
            peak={},
            base=a,
            spring=b,
            extra=b and not add["hold"],
            gapfill=bool(meta.get("gapfill")),
        )
        for k, v in pred.items():
            v = np.array(v)
            assert (
                v.shape == target[m].shape and (v >= 0).all() and np.isfinite(v).all()
            )
            dist2 = np.sum(((v - target[m]) * s["um"]) ** 2, axis=-1)
            row["ss"][k] = float(dist2.sum())
            row["peak"][k] = float(dist2.max() ** 0.5)
        res.append(row)
    return dict(
        pins={
            n: digest(ROOT / (n + ".json"))
            for n in ["lock", "gate"] + ([] if no_vc else ["freeze"])
        },
        rows=res,
        summary=summary(res),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--without-vc", action="store_true")
    opts = p.parse_args()
    result = score(opts.without_vc)
    safe(ROOT / ("partial.json" if opts.without_vc else "scores.json"), result)
    for k, v in result["summary"].items():
        if k not in ("scrolls", "pair", "bands", "by_size"):
            print(k, v)
