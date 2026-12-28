"""Late native comparison. The driver sees only the two rings and masked centres."""

import argparse
import hashlib
import json
import math
import struct
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE / "outputs/qa/atlas01"
DOC = HERE / "docs/prize" if (HERE / "docs/prize").is_dir() else HERE
STREAM = "2ed346bcbea262d0eed9790bd102be0ada9af09d8babb96a67ea002669d93d78"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(p):
    return json.loads(p.read_text())


def predict(binary):
    import numpy as np

    from prize_sites import safe

    binary = binary.resolve(strict=True)
    job = ROOT / "job"
    frames = bytearray()
    inputs = []
    for i, row in enumerate(load(job / "jobs.json")):
        if row["mask"] != f"masked/{i + 1:04}.npy":
            raise ValueError("unexpected input")
        g = np.load(job / row["mask"], allow_pickle=False)
        r = {9: 1, 25: 2}[int((g[..., 0] < 0).sum())]
        a = np.ascontiguousarray(g[4 - r : 9 + r, 4 - r : 9 + r], dtype="<f4")
        inputs.append(a)
        frames.extend(struct.pack("<III", len(a), len(a), 0) + a.tobytes())
    if hashlib.sha256(frames).hexdigest() != STREAM:
        raise ValueError("mask sequence drift")
    vals = subprocess.check_output([binary], input=frames, cwd=job, timeout=300)
    out = []
    pos = 0
    for a in inputs:
        n = struct.unpack_from("<I", vals, pos)[0]
        pos += 4
        b = np.frombuffer(vals, dtype="<f4", count=a.size, offset=pos).reshape(a.shape)
        pos += a.nbytes
        m = a[..., 0] < 0
        if (
            not np.array_equal(a[~m], b[~m])
            or np.count_nonzero((b[m] >= 0).all(1)) != n
        ):
            raise ValueError("changed support")
        out.append(b[m].tolist() if n == m.sum() else None)
    if pos != len(vals):
        raise ValueError("extra bytes")
    safe(ROOT / "native.json", {"stream": STREAM, "driver": sha(binary), "values": out})
    print("Native results sealed", sha(ROOT / "native.json"))


def totals(rows, reference):
    def group(ids):
        n = sum(reference[j]["nodes"] for j in ids)
        if n == 0:
            raise ValueError("no numerical pairs")
        return dict(
            sites=len(ids),
            nodes=n,
            rmse={
                k: math.sqrt(
                    math.fsum(
                        rows[j]["ss"] if k == "vc" else reference[j]["ss"][k]
                        for j in ids
                    )
                    / n
                )
                for k in ("vc", "mend", "plate")
            },
            peak=max(rows[j]["peak"] for j in ids),
            wins_mend=sum(reference[j]["ss"]["mend"] < rows[j]["ss"] for j in ids),
        )

    ids = [i for i, x in enumerate(rows) if x is not None]
    common = [i for i in ids if "gapfill" in reference[i]["ss"]]
    return dict(
        all=group(ids),
        common=group(common),
        clear=group(
            [i for i in common if reference[i]["base"] and reference[i]["gapfill"]]
        ),
        bands=[
            group([i for i in common if reference[i]["band"] == k]) for k in range(3)
        ],
        by_scroll={
            k: group([i for i in ids if reference[i]["scroll"] == k])
            for k in sorted({r["scroll"] for r in reference})
        },
    )


def score():
    import numpy as np

    from prize_sites import safe

    vc = load(ROOT / "native.json")
    reference = load(ROOT / "partial.json")["rows"]
    if vc["stream"] != STREAM or len(reference) != 600:
        raise ValueError("unexpected inputs")
    hashes = load(DOC / "atlas-inputs.json")["atlas01"]["charts"]
    values = []
    for r, v in zip(reference, vc["values"], strict=True):
        if v is None:
            values.append(None)
            continue
        src = ROOT / "charts" / (r["chart"] + ".npy")
        if sha(src) != hashes[src.name]:
            raise ValueError("wrong source")
        x, y = r["x"], r["y"]
        side = {9: 1, 25: 2}[r["nodes"]]
        pts = np.load(src, allow_pickle=False)[
            y - side : y + side + 1, x - side : x + side + 1
        ].reshape(-1, 3)
        err = [math.dist(p, q) * r["um"] for p, q in zip(pts, v, strict=True)]
        values.append(dict(ss=math.fsum(e * e for e in err), peak=max(err)))
    record = dict(
        driver=vc["driver"],
        stream=STREAM,
        receipt=sha(ROOT / "native.json"),
        rows=values,
        summary=totals(values, reference),
    )
    safe(ROOT / "vc-scores.json", record)
    print(record["summary"]["all"], record["summary"]["common"])


def check():
    report = load(DOC / "vc-numeric.json")
    ref = load(DOC / "atlas.json")[0]["rows"]
    if (
        report["stream"] != STREAM
        or len(report["rows"]) != 600
        or totals(report["rows"], ref) != report["summary"]
    ):
        raise ValueError("changed totals")
    print(report["summary"]["common"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cmds = cli.add_subparsers(dest="action", required=True)
    cmds.add_parser("predict").add_argument("binary", type=Path)
    cmds.add_parser("score")
    cmds.add_parser("check")
    args = cli.parse_args()
    if args.action == "predict":
        predict(args.binary)
    elif args.action == "score":
        score()
    else:
        check()
