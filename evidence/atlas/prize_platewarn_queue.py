"""Write a review queue from risk scores and site locators, without evaluation labels."""

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent / "outputs/qa"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(p):
    return json.loads(p.read_text())


def order(scores, sites, budget):
    if budget < 0 or budget > len(scores):
        raise ValueError("inconsistent review budget")
    entries = []
    for i, (row, s) in enumerate(zip(scores, sites, strict=True), 1):
        if row["id"] != s["id"] or row["id"] != i:
            raise ValueError("site order changed")
        v = row["score"]["model"]
        if v is not None and not math.isfinite(v):
            raise ValueError("use a null score for invalid estimates")
        entries.append((v, i, s))
    entries.sort(
        key=lambda r: (r[0] is not None, -r[0] if r[0] is not None else 0, r[1])
    )
    for rank, (v, idx, s) in enumerate(entries, 1):
        if rank <= budget or v is None:
            yield (
                rank,
                idx,
                s["scroll"],
                s["chart"],
                s["y"],
                s["x"],
                "missing" if v is None else round(v, 7),
            )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--count", type=int, default=30)
    args = cli.parse_args()
    root = BASE / "platewarn01"
    sites = BASE / "plateplus01" / "sites.json"
    ranks = root / "ranks.json"
    pins = load(root / "freeze.json")
    if (
        sha(ranks) != pins["ranks.json"]
        or sha(root / "lock.json") != pins["lock.json"]
        or sha(sites) != load(root / "lock.json")["sites.json"]
    ):
        raise ValueError("changed rank or locator")
    queue = list(order(load(ranks), load(sites), args.count))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["rank", "id", "scroll", "chart", "row", "column", "log_risk"])
    writer.writerows(queue)


if __name__ == "__main__":
    main()
