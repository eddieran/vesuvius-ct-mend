"""Recompute a local ink-response comparison from an aligned .05 mesh and raw L0."""

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import spring_review

gm = spring_review.gm

import shift_blend
import shift_halo
from sources import MODEL_SHA, sha


def _window(grid, yx):
    if len(yx) != 2 or any(
        not isinstance(i, (int, np.integer)) or i < 128 or i % 128 for i in yx
    ):
        raise ValueError("Expected two interior multiples of 128 in Y X order")
    center = [(int(i) + 74) // 20 for i in yx]
    if any(i < 8 or i + 8 >= n for i, n in zip(center, grid.shape[:2], strict=True)):
        raise ValueError("Window crosses the mesh boundary")
    chart = grid[tuple(slice(i - 8, i + 9) for i in center)]
    if gm.mend.invalid(chart).any():
        raise ValueError("Incomplete 17x17 mesh neighborhood")
    return center, chart


def _render(mesh, volume, yx):
    grid, meta, stamp, size, chunks, sep = gm.inspect(mesh, volume)
    if not np.all(np.asarray(meta["scale"], "f") == np.float32(0.05)):
        raise ValueError("Only .05 grids use this raster convention")
    if sep != "/" or not np.all(chunks == 128):
        raise ValueError("Expected 128-cube slash-separated raw blocks")
    center, chart = _window(grid, yx)
    row = {"y": int(yx[0]), "x": int(yx[1])}
    repair = mesh / "repair.json"
    pins = {}
    if repair.exists():
        details = json.loads(repair.read_text())
        source = details.get("input", {})
        if any(source.get(k) != stamp[k] for k in ("volume", "headers")):
            raise ValueError("Repair targets a different CT")
        pins = details.get("tile_sha256", {})
    # Reject rays into Zarr's last-block padding even when those bytes exist.
    for _, base, _ in shift_halo._strips(chart, row):
        if np.any(base.reshape(3, -1).max(axis=1) + 1 >= size):
            raise ValueError("Sample outside the registered CT")
    blocks = {}

    def get(key):
        p = volume / "0" / key
        if p.stat().st_size != 128**3:
            raise ValueError("Truncated CT block " + key)
        raw = p.read_bytes()
        blocks[key] = gm.digest(raw)
        if key in pins and blocks[key] != pins[key]:
            raise ValueError("CT block differs from repair " + key)
        return raw

    stack = shift_halo.render(chart, row, get)
    report = {
        "recomputed": True,
        "origin_yx": list(row.values()),
        "center_node_yx": center,
        "coordinates": "Local mesh raster. Pixel (0,0) in the score maps is origin_yx. Stack ZYX has a 64 pixel halo on each edge.",
        "mesh_sha256": stamp["source"],
        "scale": meta["scale"],
        "ct_headers_sha256": stamp["headers"],
        "ct_blocks_sha256": dict(sorted(blocks.items())),
        "repair_headers_verified": repair.exists(),
        "repair_blocks_verified": len(blocks.keys() & pins.keys()),
        "registration": "Supply the corresponding registered L0 scan. Header checks alone cannot establish physical alignment.",
        "notice": "Model responses only. No ink labels or transcription. These scores cannot establish readable text.",
    }
    return stack, report, stamp


def _predict(stack, weights):
    import torch

    import ink

    torch.set_num_threads(4)
    return shift_blend.predict(stack, ink.load_model(weights))


def _write(folder, stack, single, blend, report):
    np.save(folder / "stack.npy", stack, allow_pickle=False)
    for name, a in (("single", single), ("blend", blend)):
        if (
            a.shape != (128, 128)
            or a.dtype != np.float32
            or not np.isfinite(a).all()
            or a.min() < 0
            or a.max() > 1
        ):
            raise ValueError("Invalid ink scores")
        np.save(folder / f"{name}.npy", a, allow_pickle=False)
        Image.fromarray(np.rint(255 * a.astype(float)).astype("u1")).save(
            folder / f"{name}.png"
        )
    left, right = single >= 0.5, blend >= 0.5
    lost, extra = left & ~right, right & ~left
    Image.fromarray(np.where(lost, 127, np.where(extra, 255, 0)).astype("u1")).save(
        folder / "flips.png"
    )
    Image.fromarray(
        np.where(left & right, 255, np.where(left | right, 127, 0)).astype("u1")
    ).save(folder / "coverage.png")
    report.update(
        model_sha256=MODEL_SHA,
        threads=4,
        layers_zero_based=[6, 22],
        threshold=0.5,
        inference="Seed 42 step 20000. Nine 128-square windows at stride 64. Symmetric Hann product normalized to peak one, floor 0.001.",
        png="Linear score times 255, nearest integer. Coverage 0/127/255 means neither/one/both >= 0.5. Flips 0/127/255 means unchanged/lost/gained from single to blend.",
        pixels=left.size,
        single_positive=int(left.sum()),
        blend_positive=int(right.sum()),
        flips=int((left != right).sum()),
        lost=int(lost.sum()),
        extra=int(extra.sum()),
        mae=float(np.mean(abs(single.astype(float) - blend))),
    )
    gm.save(folder / "report.json", report)
    (folder / "manifest.sha256").write_text(
        "".join(f"{sha(p)}  {p.name}\n" for p in sorted(folder.iterdir()))
    )


def run(mesh, volume, weights, out, yx):
    """Render a fresh local stack and publish both scores together."""
    mesh, volume, weights, out = map(Path, (mesh, volume, weights, out))
    gm.outside(out, mesh, volume, weights)
    if sha(weights) != MODEL_SHA:
        raise ValueError("Unrecognized weights")
    stack, report, stamp = _render(mesh, volume, yx)
    single, blend = _predict(stack, weights)
    if (
        stamp != gm.identity(mesh, volume)
        or sha(weights) != MODEL_SHA
        or any(
            sha(volume / "0" / key) != h
            for key, h in report["ct_blocks_sha256"].items()
        )
    ):
        raise ValueError("Inputs changed during inference")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp) / "window"
        stage.mkdir()
        _write(stage, stack, single, blend, report)
        gm.outside(out, mesh, volume, weights)
        stage.rename(out)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("mesh", "volume", "weights", "out"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--yx", nargs=2, type=int, required=True, metavar=("Y", "X"))
    args = parser.parse_args()
    summary = run(**vars(args))
    print(json.dumps({k: summary[k] for k in ("origin_yx", "pixels", "flips", "mae")}))
