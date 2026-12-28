"""Select chart prefixes. A column is unpacked only in RAM. Check grid size and bounds."""

import numpy as np

from prize_source import ROOT, Index, ThreadPoolExecutor, json, pq, shutil, subprocess

SHARDS = {
    1: ["0125"],
    11: ["0826"],
    14: ["1203"],
    15: ["1218"],
    17: ["1545"],
    9: ["0813"],
    6: ["0358"],
    4: ["0191", "0257", "0268"],
}


class Columns(Index):
    def __init__(self, i, last):
        super().__init__(i)
        self.limit = (6 + (last + 1) // 4) * 1024**2

    def read(self, size):
        if size < 2**20:
            return super().read(size)
        a = self.p
        self.p += size
        end = a + min(self.limit, size)
        stride = 12 * 1024**2

        def part(p):
            stop = min(end, p + stride)
            raw = subprocess.check_output(
                [
                    "curl",
                    "-q",
                    "-fsSL",
                    "--proto",
                    "=https",
                    "--proto-redir",
                    "=https",
                    "--retry",
                    "4",
                    "-m",
                    "120",
                    "-r",
                    f"{p}-{stop - 1}",
                    "--max-filesize",
                    str(stop - p),
                    self.url,
                ]
            )
            if len(raw) != stop - p:
                raise ValueError("short range")
            return raw

        data = b"".join(pool.map(part, range(a, end, stride)))
        # Arrow checks allocation size before iterating. Make the unused tail invalid
        # (not zero-filled). A reader reaching that tail must fail to parse a page.
        return data.ljust(size, b"\xff")


def grids(i, items):
    cat = json.loads((ROOT / "catalog.json").read_text())[i]
    ids = []
    for k in items:
        take = [
            j
            for j, r in enumerate(cat)
            if r["scroll"] == "PHerc" + k
            and r["3DINK_PRIZE_ALLOWED"]
            and r["area_cm2"] > 0.10
        ][:3]
        if len(take) != 3:
            raise ValueError(k)
        ids.extend(take)

    def path(j):
        return ROOT / f"charts/{i}-{j}.npy"

    if all(path(j).is_file() for j in ids):
        return
    path(0).parent.mkdir(exist_ok=True)
    if shutil.disk_usage(ROOT).free < 800 * 1024**2:
        raise OSError("disk reserve")
    f = pq.ParquetFile(Columns(i, max(ids)))
    labels = f.read(
        columns=["id", "size_vx", "box_min_xyz", "box_max_xyz"], use_threads=False
    ).to_pylist()
    print(i, ids, flush=True)
    out = {j: [] for j in ids}
    for axis in "xyz":
        for j, b in enumerate(
            f.iter_batches(columns=[axis], batch_size=1, use_threads=False)
        ):
            if j in out:
                v = b.column(0)[0].values
                r = labels[j]
                a = v.flatten().to_numpy().reshape(len(v), -1)
                if not (
                    r["id"] == cat[j]["id"]
                    and tuple(np.array(r["size_vx"])[::-1])
                    == tuple(2 * np.array(a.shape))
                ):
                    raise ValueError((r, a.shape))
                out[j].append(a.copy())
            if j == max(ids):
                break
        print(i, axis, "ok", flush=True)
    for j in ids:
        r = labels[j]
        g = np.stack(out[j], axis=-1)
        ok = (g >= 0).all(-1)
        if not (
            g.dtype == np.float32
            and np.isfinite(g).all()
            and np.all(g[~ok] == -1)
            and np.all(g[ok].min(0) >= np.array(r["box_min_xyz"]) - 2)
            and np.all(g[ok].max(0) <= np.array(r["box_max_xyz"]) + 2)
        ):
            raise ValueError((r, g[ok].min(0), g[ok].max(0)))
        if not path(j).exists():
            with path(j).open("xb") as stream:
                np.save(stream, g, allow_pickle=False)
        assert np.array_equal(np.load(path(j)), g)


if __name__ == "__main__":
    with ThreadPoolExecutor(6) as pool:
        for i, items in SHARDS.items():
            grids(i, items)
