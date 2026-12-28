"""Read the ATLAS Parquet index with bounded HTTP requests. No full shard required."""

import io
import json
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REV = "fabd0c5496d5584a5f4c5783ee60d471198e182f"
ROOT = Path(__file__).resolve().parent / "outputs/qa/atlas01"
sys.path.insert(0, str(ROOT / "lib"))
import pyarrow.parquet as pq

BASE = "https://huggingface.co/datasets/Qualzz20/ATLAS-15k/resolve/" + REV + "/data/"
LIST = "https://huggingface.co/api/datasets/Qualzz20/ATLAS-15k/tree/" + REV + "/data"


def download(url, dest, span=None, limit=1024**2):
    if not dest.exists():
        if shutil.disk_usage(ROOT).free < 750 * 1024**2 + limit:
            raise OSError("disk reserve")
        args = [
            "curl",
            "-q",
            "-fsSL",
            "--proto",
            "=https",
            "--proto-redir",
            "=https",
            "-m",
            "90",
            "--retry",
            "3",
            "--max-filesize",
            str(limit),
        ]
        if span:
            args += ["-r", f"{span[0]}-{span[1] - 1}"]
        body = subprocess.check_output([*args, url])
        if span and len(body) != span[1] - span[0]:
            raise ValueError("incomplete byte range")
        dest.parent.mkdir(exist_ok=True, parents=True)
        with dest.open("xb") as out:
            out.write(body)
    return dest.read_bytes()


class Index(io.RawIOBase):
    def __init__(self, i):
        self.i = i
        info = json.loads(download(LIST, ROOT / "shards.json"))[i]
        self.n = info["size"]
        name = f"train-{i:05d}-of-00018.parquet"
        assert info["path"] == "data/" + name
        self.url = BASE + name
        self.p = 0
        self.prefix = self.get(0, 65536)
        self.footer = self.get(self.n - 65536, self.n)

    def get(self, a, b):
        return download(self.url, ROOT / f"idx/{self.i}-{a}-{b}", (a, b))

    def readable(self):
        return True

    def seekable(self):
        return True

    def seek(self, p, w=0):
        self.p = p + [0, self.p, self.n][w]
        return self.p

    def tell(self):
        return self.p

    def read(self, size):
        p = self.p
        self.p += size
        if p >= self.n - 65536:
            return self.footer[p - self.n + 65536 : p - self.n + 65536 + size]
        if self.p <= 65536:
            return self.prefix[p : self.p]
        return self.get(p, p + size)


def metadata(i):
    table = pq.ParquetFile(Index(i))
    if table.num_row_groups != 1:
        raise ValueError("unexpected parquet layout")
    rows = table.read(
        columns=["id", "scroll", "scan", "area_cm2", "voxel_um", "3DINK_PRIZE_ALLOWED"],
        use_threads=False,
    ).to_pylist()
    print(
        i,
        [
            (r["scroll"], j)
            for j, r in enumerate(rows)
            if (j == 0 or r["scroll"] != rows[j - 1]["scroll"])
        ],
        sum(r["3DINK_PRIZE_ALLOWED"] for r in rows[:20]),
        flush=True,
    )
    return rows


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True, parents=True)
    download(LIST, ROOT / "shards.json")
    with ThreadPoolExecutor(5) as pool:
        records = list(pool.map(metadata, range(18)))
    assert sum(map(len, records)) == 14678
    (ROOT / "catalog.json").write_text(json.dumps(records))
