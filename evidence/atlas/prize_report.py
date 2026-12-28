"""Verify both numerical ledgers without scans, NumPy or a network."""

import json
import math
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
DOC = HERE / "docs/prize" if (HERE / "docs/prize").is_dir() else HERE


def check(data, follow):
    rows = data["rows"]
    names = ["mend", "plate", "blend" if follow else "dense", "gapfill"]
    if [r["id"] for r in rows] != list(range(1, 301 if follow else 601)):
        raise ValueError("missing or duplicate site")
    counts = Counter((r["scroll"], r["band"]) for r in rows)
    if len(counts) != (15 if follow else 30) or set(counts.values()) != {20}:
        raise ValueError("band sizes")
    if len({(r["chart"], r["y"], r["x"]) for r in rows}) != len(rows):
        raise ValueError("duplicate location")
    for r in rows:
        if r["nodes"] not in (9, 25) or set(r["ss"]) != set(r["peak"]):
            raise ValueError("wrong dimensions")
        for key, q in r["ss"].items():
            p = r["peak"][key]
            if not (
                math.isfinite(p)
                and p >= 0
                and p * p <= q * (1 + 1e-9)
                and q <= r["nodes"] * p * p * (1 + 1e-9)
            ):
                raise ValueError("impossible peak")

    def verify(sub, metrics, keys):
        sub = [r for r in sub if all(k in r["ss"] for k in keys)]
        n = sum(r["nodes"] for r in sub)
        if metrics["n"] != len(sub) or metrics["points"] != n:
            raise ValueError("wrong denominator")
        for k in keys:
            v = math.sqrt(math.fsum(r["ss"][k] for r in sub) / n)
            if (
                not math.isclose(v, metrics["rmse"][k], rel_tol=1e-10)
                or max(r["peak"][k] for r in sub) != metrics["peak"][k]
            ):
                raise ValueError("wrong total")

    s = data["summary"]
    primary = s["common" if follow else "numeric"]
    verify(rows, primary, names)
    if follow:
        verify(rows, s["all"], names[:-1])
        verify([r for r in rows if r["pass_base"]], s["passed"], names[:-1])
        for key, m in s["by_family"].items():
            verify([r for r in rows if r["scroll"] == key], m, names[:-1])
    else:
        verify([r for r in rows if r["base"] and r["gapfill"]], s["accepted"], names)
        for key, m in s["scrolls"].items():
            verify([r for r in rows if r["scroll"] == key], m, names)
        for k, m in enumerate(s["bend"]):
            verify([r for r in rows if r["band"] == k], m, names)
        for key, m in s["gates"].items():
            sub = [r for r in rows if r[key]]
            method = "gapfill" if key == "gapfill" else "mend"
            verify(sub, m, [method])
            if m["over_half_pitch"] != sum(r["peak"][method] > r["um"] for r in sub):
                raise ValueError("risk count")
    return primary


def main():
    records = json.loads((DOC / "atlas.json").read_text())
    if {r["scroll"] for r in records[0]["rows"]} & {
        r["scroll"] for r in records[1]["rows"]
    }:
        raise ValueError("reused family")
    for follow, record in enumerate(records):
        print(check(record, follow))
    print("Verified 900 numerical records. No original mesh or CT accessed.")


if __name__ == "__main__":
    main()
