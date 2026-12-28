"""Prepare masked PHerc. 139 w035 frames without consulting ink annotations."""

import itertools
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor

from curvature import SEGMENTS, load_mesh
from mend import bounds, invalid
from sources import BUCKET, CACHE, CT, ROOT, sha

PLAN_PIN = "998ea48b8f59797335c4b37eebedc9132ddffdfdbec7e49ba295d82ab0ab0955"
CHUNK_PIN = "689429cf1887b72be0f0892c8874b7083094e48689ff1f0c71a809e95f080e6e"
WORK = ROOT / "outputs/qa/inkplus01"
DOCS = ROOT / "docs/prize"
PLAN = DOCS / "inkplus-plan.md"
DIRS = {
    "north": (-1, 0),
    "south": (1, 0),
    "east": (0, 1),
    "west": (0, -1),
    "centre": (0, 0),
}


def sites():
    for name, (dy, dx) in DIRS.items():
        y0, x0 = 2432 + 1024 * dy, 2048 + 1024 * dx
        for y, x in itertools.product(range(11, 284, 8), range(8, 255, 8)):
            if y0 + 64 <= 20 * y <= y0 + 960 and x0 + 64 <= 20 * x <= x0 + 960:
                yield {"group": name, "y": y, "x": x}


def masked(full, row, erase=True):
    y, x = row["y"], row["x"]
    a = full[y - 5 : y + 6, x - 5 : x + 6].copy()
    if a.shape != (11, 11, 3) or invalid(a).any():
        raise ValueError("Incomplete local chart")
    if erase:
        a[3:8, 3:8] = -1
    return a


def keys(a):
    lo, hi = bounds(a)
    for key in itertools.product(
        *(range(i, j + 1) for i, j in zip(lo // 128, (hi - 1) // 128))
    ):
        yield CT + "/0/" + "/".join(map(str, key))


def local(key):
    return CACHE / key if (CACHE / key).is_file() else WORK / "cache" / key


def obtain(key):
    p = local(key)
    if not p.exists():
        p.parent.mkdir(exist_ok=True, parents=True)
        tmp = p.with_suffix(".part")
        subprocess.run(
            [
                "curl",
                "-q",
                "--proto",
                "=https",
                "-fsS",
                "--max-filesize",
                str(128**3),
                "--max-time",
                "75",
                "--retry",
                "2",
                "--retry-all-errors",
                "-o",
                str(tmp),
                BUCKET + key,
            ],
            check=True,
        )
        if tmp.stat().st_size != 128**3:
            raise ValueError(key)
        tmp.rename(p)
    if p.stat().st_size != 128**3:
        raise ValueError(key)
    return f"{sha(p)}  {key}\n"


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    grid = load_mesh(SEGMENTS["w035"])
    jobs = list(sites())
    names = sorted({k for row in jobs for k in keys(masked(grid, row))})
    new = sum(not (CACHE / n).is_file() for n in names)
    if len(jobs) != 145 or new > 810:
        raise ValueError((len(jobs), new))
    data = (
        json.dumps({"plan": sha(PLAN), "jobs": jobs, "tiles": names}, indent=2) + "\n"
    )
    path = WORK / "plan.json"
    if path.exists() and path.read_text() != data:
        raise ValueError("Protocol changed")
    if not path.exists():
        path.write_text(data)
    if sha(path) != PLAN_PIN:
        raise ValueError("Unrecognized sampling plan")
    print(
        "Frozen",
        sha(path),
        "jobs",
        len(jobs),
        "chunks",
        len(names),
        "new",
        new,
        flush=True,
    )
    with ThreadPoolExecutor(max_workers=8) as pool:
        lines = []
        for line in pool.map(obtain, names):
            lines.append(line)
            if len(lines) % 100 == 0:
                print("Verified", len(lines), flush=True)
    path = WORK / "chunks.sha256"
    if not path.exists():
        path.write_text("".join(lines))
    if path.read_text() != "".join(lines):
        raise ValueError("Cache drift")
    if sha(path) != CHUNK_PIN:
        raise ValueError("Unexpected public CT chunk digest")
    print("Verified", len(lines), sha(path), flush=True)


if __name__ == "__main__":
    main()
