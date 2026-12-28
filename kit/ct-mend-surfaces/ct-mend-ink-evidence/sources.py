"""Bounded, anonymous access to the two pinned PHerc. 139 OME-Zarr subsets."""
import hashlib
import json
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import zarr

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "outputs/cache"
BUCKET = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
CT = "PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr"
SEGMENT = "PHerc0139/segments/20260317000000-w035_2026031718"
SURFACE = "PHerc0139/segments/20260317000000-w035_2026031718/surface-volumes/9.362um-1.2m-113keV-volume-20250728140407.zarr"
ANNOTATIONS = SEGMENT + "/ink-labels/9.362um-volume-20250728140407/20260918"
WEIGHTS = "https://huggingface.co/scrollprize/ink_9um/resolve/7109667e2607db1b90c37c8b09cb876ea7fe7bb1/hybrid_3d2d-seed42/step-020000.pth"
MODEL_SHA = "c72023e13ea466fe1e579ed012eb209b909d79b501b7e1839a27c58ee6f5c6e4"
ROI = (slice(2432, 3456), slice(2048, 3072))
CT_ROI = (1311, slice(128, 640), slice(128, 640))


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def inputs():
    """Local path, public URL, maximum size. A missing chunk must never become zero."""
    yield "seed42.pth", WEIGHTS, 138360039
    for root, level, z, ys, xs, depth in (
        (CT, 3, 10, range(1, 5), range(1, 5), 128),
        (SURFACE, 0, 0, range(19, 27), range(16, 24), 28),
    ):
        for key in (".zattrs", f"{level}/.zarray"):
            name = f"{root}/{key}"
            yield name, BUCKET + name, 65536
        for y in ys:
            for x in xs:
                name = f"{root}/{level}/{z}/{y}/{x}"
                yield name, BUCKET + name, depth * 128 * 128


def supervision():
    for kind in ("inklabels", "supervision"):
        for key in ("zarr.json", "c/0/0"):
            name = f"{ANNOTATIONS}/{kind}.zarr/0/{key}"
            yield name, BUCKET + name, 2**22


def digest_list(base, names):
    return "".join(f"{sha(base / name)}  {name}\n" for name in sorted(names))


def prepare(items, lock, online=False):
    expected = {name: h for h, name in (s.split("  ", 1) for s in lock.read_text().splitlines())}
    items = list(items)
    if set(expected) != {key for key, _, _ in items} or len(expected) != len(items):
        raise ValueError(f"File set differs from {lock}")

    def obtain(item):
        name, url, limit = item
        dest = CACHE / name
        if dest.exists() and sha(dest) == expected[name]:
            return
        if not online:
            raise ValueError(f"Missing or corrupt cache: {name}. Retry with --online.")
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as f:
            tmp = Path(f.name)
        try:
            subprocess.run(["curl", "-q", "-fsSL", "--proto", "=https", "--proto-redir",
                            "=https", "--retry", "2", "--max-time", "180",
                            "--max-filesize", str(limit), "-o", str(tmp), url], check=True)
            if tmp.stat().st_size > limit or sha(tmp) != expected[name]:
                raise ValueError(f"Unexpected bytes from {url}")
            tmp.replace(dest)
        finally:
            tmp.unlink(missing_ok=True)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(obtain, items))


def read_volume(root, level, selection):
    metadata = json.loads((CACHE / root / ".zattrs").read_text())["multiscales"][0]
    if [a["name"] for a in metadata["axes"]] != ["z", "y", "x"]:
        raise ValueError("Expected ZYX")
    array = zarr.open_array(CACHE / root / str(level), mode="r")
    return array[selection]
