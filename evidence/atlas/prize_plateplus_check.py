"""Check reported sums with the standard library or rebuild from local predictions."""

import hashlib
import json
import math
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
DOC = BASE / "docs/prize" if (BASE / "docs/prize").is_dir() else BASE
ROOT = BASE / "outputs/qa/plateplus01"
KEYS = ("plate", "mend", "blend", "geom", "plus", "gapfill", "vc")
FAMILIES = ["PHerc0009B", "PHerc0306B", "PHerc0800", "PHerc0814", "PHerc0841"]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(p):
    return json.loads(p.read_text())


def group(rows, keys):
    summary = {}
    count = sum(r["n"] for r in rows)
    for k in keys:
        summary[k] = dict(
            rmse=math.sqrt(math.fsum(r["ss"][k] for r in rows) / count),
            peak=max(r["peak"][k] for r in rows),
            wins_vs_plate=sum(r["ss"][k] < r["ss"]["plate"] for r in rows),
            loses_to_plus=sum(r["ss"]["plus"] < r["ss"][k] for r in rows),
            above_voxel=sum(r["peak"][k] > r["um"] for r in rows),
        )
    return dict(sites=len(rows), nodes=count, methods=summary)


def summarize(rows):
    if [r["id"] for r in rows] != list(range(1, 301)):
        raise ValueError("missing or disordered cases")
    for row in rows:
        if row["n"] not in (9, 25) or row["um"] <= 0:
            raise ValueError("invalid mask")
        if set(row["ss"]) != set(KEYS) or set(row["peak"]) != set(KEYS):
            raise ValueError("not all numerical estimates present")
        for k in KEYS:
            value = row["ss"][k]
            peak2 = row["peak"][k] ** 2
            if not (
                math.isfinite(value)
                and row["peak"][k] >= 0
                and peak2 <= value + 1e-8 <= row["n"] * peak2 + 2e-8
            ):
                raise ValueError("inconsistent error values")
    if any(
        sum(r["scroll"] == f and r["band"] == b for r in rows) != 20
        for f in FAMILIES
        for b in range(3)
    ):
        raise ValueError("unexpected groups")
    return dict(
        all=group(rows, KEYS),
        families={
            f: group([r for r in rows if r["scroll"] == f], KEYS) for f in FAMILIES
        },
        bands={
            k: group([r for r in rows if r["band"] == i], KEYS)
            for i, k in enumerate(("low", "middle", "high"))
        },
        sizes={str(n): group([r for r in rows if r["n"] == n], KEYS) for n in (9, 25)},
        without={
            f: group([r for r in rows if r["scroll"] != f], KEYS) for f in FAMILIES
        },
    )


def build():
    """Read source crops by site, independently check each error in chart units."""
    import numpy as np

    from prize_plateplus_vc import STREAM
    from prize_sites import safe

    rows = load(ROOT / "evaluation.json")["rows"]
    vc = load(ROOT / "native.json")
    if vc["stream"] != STREAM:
        raise ValueError("wrong native stream")
    hashes = load(ROOT / "charts.json")
    correction = load(ROOT / "job/plus.json")
    for row, r, p, v in zip(
        rows, load(ROOT / "sites.json"), correction, vc["values"], strict=True
    ):
        if row["id"] != r["id"] or row["scroll"] != r["scroll"]:
            raise ValueError("wrong mask order")
        path = ROOT / "charts" / (r["chart"] + ".npy")
        if hashes[path.name] != sha(path):
            raise ValueError("chart changed")
        x, y, rad = r["x"], r["y"], r["r"]
        ref = np.load(path, allow_pickle=False)[
            y - rad : y + rad + 1, x - rad : x + rad + 1
        ].reshape(-1, 3)
        pred = load(ROOT / f"job/pred/{r['id'] - 1:04}.json")["xyz"]
        pred.update(p)
        pred["vc"] = v
        pred["blend"] = [
            [0.9 * a + 0.1 * b for a, b in zip(u, w, strict=True)]
            for u, w in zip(pred["plate"], pred["mend"], strict=True)
        ]
        if len(ref) != row["n"]:
            raise ValueError("wrong vertex count")
        for k in KEYS:
            errors = [
                math.dist(a, b) * r["um"] for a, b in zip(pred[k], ref, strict=True)
            ]
            expected = dict(ss=math.fsum(e * e for e in errors), peak=max(errors))
            for metric, value in expected.items():
                if k == "vc":
                    row[metric][k] = value
                elif not math.isclose(
                    row[metric][k], value, rel_tol=1e-11, abs_tol=1e-9
                ):
                    raise ValueError("recalculation failed")
    dev = load(ROOT / "development.json")
    record = dict(
        heldout=dict(rows=rows, summary=summarize(rows)),
        development=dict(rows=dev["rows"], summary=dev_totals(dev["rows"])),
        hashes={
            k: sha(ROOT / k)
            for k in [
                "correction-lock.json",
                "correction-freeze.json",
                "evaluation.json",
                "development.json",
                "native.json",
                "weights.json",
                "sites.json",
            ]
        },
        charts=hashes,
        ct=load(ROOT / "ct.json"),
        vc_stream=STREAM,
        vc_binary=vc["driver"],
    )
    safe(ROOT / "numeric.json", record)


def dev_totals(rows):
    keys = KEYS[:5]
    families = sorted({r["scroll"] for r in rows})
    if (
        len(rows) != 900
        or len({f[:9] for f in families}) != 15
        or {f[:9] for f in families} & {f[:9] for f in FAMILIES}
    ):
        raise ValueError("inconsistent development families")
    if any(sum(r["scroll"] == f for r in rows) != 60 for f in families):
        raise ValueError("incomplete development")
    if {r["scroll"] for r in rows[:600]} & {r["scroll"] for r in rows[600:]}:
        raise ValueError("development split overlap")
    return dict(
        first=group(rows[:600], keys),
        second=group(rows[600:], keys),
        all=group(rows, keys),
        families={
            f: group([r for r in rows if r["scroll"] == f], keys) for f in families
        },
    )


def check(doc):
    for k, fn in (("heldout", summarize), ("development", dev_totals)):
        summary = fn(doc[k]["rows"])
        if summary != doc[k]["summary"]:
            raise ValueError("inconsistent table")
        print(k, summary["all"])


if __name__ == "__main__":
    if sys.argv[1:] == ["--local"]:
        build()
        check(load(ROOT / "numeric.json"))
    elif sys.argv[1:]:
        raise SystemExit("use --local to rebuild or omit options for the public report")
    else:
        check(load(DOC / "plateplus.json"))
