"""Isolated worker. No reference mesh or intact coordinate file is an input."""

import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.linalg import spsolve

import ct_mend
import gapfill_reference
import grid_mend
import native
import sheet_repair
import sparse_ct
import spring_review


class Pitch(sparse_ct.Support):
    def __init__(self, tile):
        self.tile = tile
        self.shape = (1271,) * 3

    def sample(self, coords, *, order, output):
        p = coords * 0.1
        if not np.isfinite(p).all() or p.min() < 0 or p.max() > 127:
            raise sparse_ct.MissingSamples("tile edge")
        return ndimage.map_coordinates(self.tile, p, order=order, output=output)


def dense(a):
    """Mixed third differences with weak plate regularisation on a complete third rim."""
    h, w = a.shape[:2]
    m = (a[..., 0] < 0).ravel()
    if min(h, w) < 7 or not m.any() or np.any(m.reshape(h, w).nonzero()[0] < 3):
        raise ValueError("bad dense window")
    if not np.all((a.reshape(-1, 3)[m] == -1)) or not np.isfinite(a).all():
        raise ValueError("bad coordinates")
    for t, n in zip(np.where(m.reshape(h, w)), (h, w)):
        if t.min() < 3 or t.max() >= n - 3:
            raise ValueError("need three rings")

    def diff(n, k):
        return sparse.csr_matrix(np.diff(np.eye(n), n=k, axis=0))

    terms = [
        sparse.kron(diff(h, k), diff(w, 3 - k)) * c
        for k, c in enumerate((1, 3**0.5, 3**0.5, 1))
    ]
    op = sparse.vstack(terms + [0.2 * sheet_repair.bending((h, w))], format="csr")
    part = op[:, m]
    g = a.astype(float).reshape(-1, 3)
    g[m] = 0
    return spsolve((part.T @ part).tocsc(), -part.T @ (op @ g))


def one(a, tile, origin):
    m = a[..., 0] < 0
    r = (int(m.sum() ** 0.5) - 1) // 2
    cut = a[4 - r : 9 + r, 4 - r : 9 + r].copy()
    mask = cut[..., 0] < 0
    assert mask.sum() == m.sum() and np.all(cut[mask] == -1)
    info = {}
    xyz = {"plate": sheet_repair.thin_plate(cut)[mask]}
    b = cut.copy()
    b[~mask] = (b[~mask] - origin[::-1]) * 10
    try:
        with grid_mend.sampling():
            sol, diag, _ = ct_mend.solve(b, Pitch(tile), np.zeros(3, dtype=int))
        check = spring_review.assess(sol, mask)
        info.update(
            base=bool(diag["accepted"]),
            warn=bool(check["warn"]),
            elastic=float(check["peak"]) * 0.1,
        )
        xyz["mend"] = sol[mask].astype(float) * 0.1 + origin[::-1]
        xyz["dense"] = (
            0.9 * dense(a[3 - r : 10 + r, 3 - r : 10 + r]) + 0.1 * xyz["mend"]
        )
    except sparse_ct.MissingSamples:
        info["support"] = "tile edge"
    try:
        peer, ok, msg = gapfill_reference.compare(a, tile, origin)
        info["gapfill"] = bool(ok)
        if (peer[m] >= 0).all():
            xyz["gapfill"] = peer[m]
        if not ok:
            info["peer_reason"] = msg
    except ValueError as err:
        if str(err) != "CT region lies outside the volume":
            raise
        info["peer_reason"] = "tile edge"
    for v in xyz.values():
        if v.shape != (m.sum(), 3) or not np.isfinite(v).all() or v.min() < 0:
            raise ValueError("bad proposal")
    return dict(info=info, xyz={k: v.tolist() for k, v in xyz.items()})


def main():
    jobs = json.loads(Path("jobs.json").read_text())

    def load(j):
        return np.load(j["mask"], allow_pickle=False)

    if sys.argv[1] == "vc":
        if (
            native.binary_sha256()
            != "5bd62af87c0392c35166d43d7d331f45f466312468ad53a2c2f1cb8ba5d196e1"
        ):
            raise ValueError("VC3D version")
        grids = []
        for j in jobs:
            a = load(j)
            r = int(((a[..., 0] < 0).sum() ** 0.5 - 1) / 2)
            grids.append(a[4 - r : 9 + r, 4 - r : 9 + r])
        pred = native.inpaint_batch(grids, methods=("upstream",))["upstream"]
        vc = [
            b[a[..., 0] < 0].tolist() if (b >= 0).all() else None
            for a, b in zip(grids, pred, strict=True)
        ]
        Path("vc.json").write_text(json.dumps(vc, allow_nan=False))
        print("VC filled", sum(v is not None for v in vc), flush=True)
        return
    for i, j in enumerate(jobs):
        if i % 3 != int(sys.argv[1]):
            continue
        p = Path("pred") / f"{i:04}.json"
        if p.exists():
            continue
        tile = np.memmap(j["tile"], mode="r", dtype="u1", shape=(128,) * 3)
        row = one(load(j), tile, np.array(j["origin"]))
        q = p.with_suffix(".part")
        q.write_text(json.dumps(row, allow_nan=False))
        q.rename(p)
        if i % 60 == 0:
            print("worker", i, flush=True)


if __name__ == "__main__":
    main()
