"""Freeze a second cohort in all diagonal neighbours before evaluating annotations."""

import json
import subprocess

from sources import BUCKET, ROOT, sha

import prize_inkplus_data as d

PLAN_PIN = "41b6abe4b504c68af6d9f4470ba98686303d7bc22e881f250d03824f88ff643c"
CHUNK_PIN = "4846b2e2be4413ef6f16dcd7bccdb8ed19a80fab64499c37c5b392400070e7fd"
WORK = ROOT / "outputs/qa/inkplus02"
PLAN = d.DOCS / "inkplus-corners-plan.md"
DIRS = {"nw": (-1, -1), "ne": (-1, 1), "se": (1, 1), "sw": (1, -1)}


def site_rows():
    for g, (dy, dx) in DIRS.items():
        y0, x0 = 2432 + dy * 1024, 2048 + dx * 1024
        for y in range(11, 284, 8):
            for x in range(8, 255, 8):
                if y0 + 64 <= 20 * y <= y0 + 960 and x0 + 64 <= 20 * x <= x0 + 960:
                    yield {"group": g, "y": y, "x": x}


def local(k):
    p = d.local(k)
    return p if p.is_file() else WORK / "cache" / k


def check_missing(n):
    # A fresh, registered kit has 84 fewer warm-cache hits than the research host.
    if n > 773:
        raise ValueError("Run the registered w035 bootstrap and axial stage first")


def main():
    from prize_inkplus_run import seal

    WORK.mkdir(parents=True, exist_ok=True)
    grid = d.load_mesh(d.SEGMENTS["w035"])
    jobs = list(site_rows())
    names = sorted({k for r in jobs for k in d.keys(d.masked(grid, r))})
    if len(names) != 927 or len(jobs) != 144:
        raise ValueError("Unexpected corner count")
    path = WORK / "plan.json"
    seal(
        path,
        json.dumps({"plan": sha(PLAN), "jobs": jobs, "tiles": names}, indent=2) + "\n",
    )
    if sha(path) != PLAN_PIN:
        raise ValueError("Unrecognized diagonal plan")
    print("Corner plan frozen", sha(path), flush=True)
    missing = [k for k in names if not local(k).exists()]
    check_missing(len(missing))
    if missing:
        tasks = []
        for k in missing:
            p = local(k)
            p.parent.mkdir(parents=True, exist_ok=True)
            tasks.append(
                'url = "'
                + BUCKET
                + k
                + '"\noutput = "'
                + str(p.with_suffix(".part"))
                + '"\n'
            )
        subprocess.run(
            [
                "curl",
                "-q",
                "--proto",
                "=https",
                "-fsS",
                "--parallel",
                "--parallel-max",
                "10",
                "--max-filesize",
                str(128**3),
                "--max-time",
                "90",
                "--retry",
                "2",
                "--config",
                "-",
            ],
            input="".join(tasks),
            text=True,
            check=True,
        )
        for k in missing:
            p = local(k)
            tmp = p.with_suffix(".part")
            if tmp.stat().st_size != 128**3:
                raise ValueError(k)
            tmp.rename(p)
    seal(WORK / "chunks.sha256", "".join(f"{sha(local(k))}  {k}\n" for k in names))
    if sha(WORK / "chunks.sha256") != CHUNK_PIN:
        raise ValueError("Unexpected public CT chunk digest")
    print("Verified", len(names), sha(WORK / "chunks.sha256"))


if __name__ == "__main__":
    main()
