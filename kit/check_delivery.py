"""Verify the review distribution and recalculate numerical summaries offline."""

import hashlib
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def check():
    items = set()
    for line in (ROOT / "CONTENTS.sha256").read_text().splitlines():
        h, k = line.split("  ", 1)
        p = ROOT / k
        if (
            p.is_symlink()
            or not p.resolve().is_relative_to(ROOT)
            or k in items
            or hashlib.sha256(p.read_bytes()).hexdigest() != h
        ):
            raise ValueError("Check failed for " + k)
        items.add(k)
    if len(items) != 222:
        raise ValueError("Distribution length changed")
    for name in ("README.md", "progress-candidate.md", "holdout.md"):
        for link in re.findall(r"\]\(([^ )]+)", (ROOT / name).read_text()):
            if not link.startswith(("https:", "#")) and link.split("#")[0] not in items:
                raise ValueError("Missing link " + link)
    print("Checked", len(items), "entries", flush=True)
    for script in ("test_replay_demo.py", "test_prepare_demo.py", "check_candidate.py"):
        subprocess.run([sys.executable, "-I", "-B", "-S", script], cwd=ROOT, check=True)


if __name__ == "__main__":
    check()
