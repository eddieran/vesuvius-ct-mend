"""Offline standard-library audit of both source packages and registered summary records."""

import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def verify():
    files = set()
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        p = ROOT / name
        require(
            p.resolve().is_relative_to(ROOT)
            and not p.is_symlink()
            and name not in files,
            name,
        )
        require(hashlib.sha256(p.read_bytes()).hexdigest() == digest, name)
        files.add(name)
    require(
        {
            "ct-mend-ink-evidence/check_ink_evidence.py",
            "check_entry.py",
            "ct-mend-grid/registered_demo.py",
            "evidence/zeros.json",
            "ct-mend-grid/evidence/metrics.json",
            "ct-mend-grid/evidence/cautions.json",
        }
        <= files,
        "Missing evidence",
    )
    return len(files)


def main():
    n = verify()
    root = ROOT / "ct-mend-grid/evidence"
    measured = json.loads((root / "metrics.json").read_text())
    warnings = json.loads((root / "cautions.json").read_text())
    zeros = json.loads((ROOT / "evidence/zeros.json").read_text())
    require(
        set(measured) == set(warnings) == set(zeros) == {"500", "139", "814", "1447"},
        "Object list",
    )
    total = [
        sum(obj[field] for obj in measured.values())
        for field in (
            "locations",
            "measured",
            "accepted",
            "accepted_nodes",
            "box_tiles_numeric",
            "used_tiles_numeric",
        )
    ]
    require(total == [65, 61, 52, 3207, 2057, 670], "Coverage")
    held = []
    flagged = []
    for k, obj in measured.items():
        accepted = {r["id"]: r["nodes"] for r in obj["sites"] if r["accepted"]}
        require(
            len(obj["sites"]) == obj["locations"]
            and len(accepted) == obj["accepted"]
            and sum(accepted.values()) == obj["accepted_nodes"],
            "Counts",
        )
        require(
            accepted
            == {r["id"]: r["n"] for r in zeros[k]}
            == {int(i): r["nodes"] for i, r in warnings[k].items()},
            "Groups",
        )
        held.extend((k, int(i)) for i, r in warnings[k].items() if r["warn"])
        flagged.extend((k, r["id"], r["zero"]) for r in zeros[k] if r["zero"])
    require(
        sorted(held) == [("1447", 5), ("814", 6), ("814", 12), ("814", 17)], "Holds"
    )
    require(flagged == [("500", 5, 52)], "Zeros")
    rows = measured["500"]["sites"]
    passed = [r for r in rows if r["accepted"]]
    common = [r for r in passed if r["gapfill_status"]["accepted"]]
    nodes = sum(r["nodes"] for r in common)
    require(
        (len(rows), len(passed), len(common), nodes) == (14, 12, 10, 626),
        "Comparison denominator",
    )
    errors = [
        round(math.sqrt(sum(r[m]["sse"] for r in common) / nodes), 3)
        for m in ("mend", "gapfill", "vc")
    ]
    require(errors == [2.358, 3.239, 5.097], "Common RMSE")
    bad = [r for r in passed if r["mend"]["peak"] > 10]
    share = (
        100 * sum(r["mend"]["sse"] for r in bad) / sum(r["mend"]["sse"] for r in passed)
    )
    require(
        [r["id"] for r in bad] == [1, 5] and round(share, 2) == 79.13, "Tail errors"
    )
    print(f"{n} file hashes, 65 sites, 52 original passes, {len(held)} extra holds")
    print(
        "500P2 common RMSE",
        errors,
        "Two largest peaks account for",
        round(share, 2),
        "% of SSE",
    )
    subprocess.run(
        [sys.executable, "-I", "-S", "-B", "check_ink_evidence.py"],
        cwd=ROOT / "ct-mend-ink-evidence",
        check=True,
    )


if __name__ == "__main__":
    main()
