"""Offline PHerc. 139 w035 T2 comparison from sealed centered slabs and raw CT."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
DOC = ROOT / "docs/ink-bridge"
CACHE = ROOT / "outputs/cache"
BATCH = ROOT / "outputs/ink-bridge-centered"
METHODS = {
    "intact": "Intact mesh",
    "mend": "CT Mend 2.1",
    "gapfill": "Gapfill",
    "vc": "VC3D",
}
INK, MUTED, GREEN, ORANGE = "#142e38", "#405765", "#41ffbd", "#ff9349"
HALF, WIDTH = 72, 435


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def checked(root, lock):
    pins = {s.split("  ")[1]: s.split("  ")[0] for s in lock.read_text().splitlines()}

    def read(name):
        path = root / name
        if name not in pins or sha(path) != pins[name]:
            raise ValueError(f"Unregistered or modified input: {name}")
        return path

    return read


def intersect(grid, z, samples=64):
    """Exact points on the bilinear mesh at constant z, for this row-monotone patch."""
    g = np.asarray(grid, float)
    if (
        not np.isfinite(g).all()
        or (g < 0).any()
        or (np.diff(g[..., 2], axis=0) <= 0).any()
    ):
        raise ValueError("Expected a valid mesh with increasing Z along rows")
    if g[0, :, 2].max() >= z or g[-1, :, 2].min() <= z:
        raise ValueError("Patch does not span the plane")
    # Include every knot crossing so that line segments never cut across cell corners.
    a, b = g[:, :-1, 2], g[:, 1:, 2]
    i, j = np.where((a - z) * (b - z) < 0)
    knots = j + (z - a[i, j]) / (b[i, j] - a[i, j])
    n = g.shape[1] - 1
    u = np.unique(np.r_[np.arange(n * samples + 1) / samples, knots])
    col = np.minimum(u.astype(int), n - 1)
    f = (u - col)[None, :, None]
    strip = (1 - f) * g[:, col] + f * g[:, col + 1]
    row = (strip[..., 2] < z).sum(axis=0) - 1
    k = np.arange(len(col))
    p, q = strip[row, k], strip[row + 1, k]
    v = (z - p[:, 2]) / (q[:, 2] - p[:, 2])
    return p + v[:, None] * (q - p)


def section(read, volume, x, y, z, half=HALF):
    """Read the exact z plane from pinned uncompressed ZYX L0 chunks."""
    if min(x, y) < half or z < 0:
        raise ValueError("Invalid CT extent")
    out = np.empty((2 * half + 1, 2 * half + 1), dtype=np.uint8)
    for iy in range((y - half) // 128, (y + half) // 128 + 1):
        for ix in range((x - half) // 128, (x + half) // 128 + 1):
            p = read(f"{volume}/0/{z // 128}/{iy}/{ix}")
            block = np.memmap(p, mode="r", dtype="u1", shape=(128, 128, 128))
            r, c = iy * 128 - y + half, ix * 128 - x + half
            a, b = max(0, r), max(0, c)
            h, w = min(len(out), r + 128), min(len(out), c + 128)
            out[a:h, b:w] = block[z % 128, a - r : h - r, b - c : w - c]
    return out


def gray(a, limits):
    low, high = limits
    if high <= low:
        raise ValueError("Empty display range")
    return Image.fromarray(
        np.clip((a.astype(float) - low) * 255 / (high - low), 0, 255).astype("u1")
    )


def window(data):
    return tuple(np.percentile(data, (1, 99)).tolist())


def line_panel(raw, curves, x, y, method):
    scale = 3
    tile = raw.resize((WIDTH, WIDTH), Image.Resampling.NEAREST).convert("RGB")
    over = Image.new("RGBA", (WIDTH * scale, WIDTH * scale))
    draw = ImageDraw.Draw(over)
    for k in dict.fromkeys(("intact", method)):
        pts = (curves[k][:, :2] - [x, y] + HALF + 0.5) * 3 * scale - 0.5
        if np.min(np.linalg.norm(pts / (WIDTH * scale) - 0.5, axis=1)) > 0.35:
            raise ValueError("Intersection misses center")
        color = GREEN if k == "intact" else ORANGE
        xy = list(map(tuple, pts))
        draw.line(xy, fill="#152328", width=11)
        draw.line(xy, fill=color, width=7)
    tile.paste(layer := over.resize(tile.size, Image.Resampling.LANCZOS), mask=layer)
    return tile


def plate(out, row, grids, stacks, read, volume, phase, pitch):
    i, j, idx = row["y"], row["x"], row["index"]
    x, y, z = np.rint(grids["intact"][i, j]).astype(int).tolist()
    curves = {
        k: intersect(m[i - 8 : i + 9, j - 8 : j + 9], z) for k, m in grids.items()
    }
    raw = section(read, volume, x, y, z)
    # Use the corrected per-axis canvas origin for the surface window, not for CT.
    v, u = np.rint(np.array([i, j]) / pitch - phase).astype(int).tolist()
    r, c = v - 2432 - 145, u - 2048 - 145
    surfaces = {
        k: a[12:16, r : r + 290, c : c + 290].mean(0) for k, a in stacks.items()
    }
    if any(a.shape != (290, 290) for a in surfaces.values()):
        raise ValueError("Surface crop outside stack")
    sw, cw = window(list(surfaces.values())), window(raw)
    display = gray(raw, cw)
    picture = Image.new("RGB", (1856, 1198), "#f9f8f3")
    d = ImageDraw.Draw(picture)

    def text(x0, y0, s, size=22, color=INK):
        d.text((x0, y0), s, font=ImageFont.load_default(size=size), fill=color)

    text(
        32,
        18,
        f"PHerc. 139   /   w035 T2     +     Mask {idx:02}    {row['shape']}",
        34,
    )
    text(1108, 26, f"Grid row {i}   col {j}     |     Intact XYZ ~ ({x}, {y}, {z})", 24)
    d.line((32, 70, 1824, 70), fill=INK, width=2)
    text(
        32,
        81,
        f"A   /   Surface CT    +    290 x 290 px around canvas (u {u}, v {v})    +    Mean of layers 12-15 (zero-based), offsets -1.5 to +1.5 voxels",
        22,
        MUTED,
    )
    text(
        32,
        617,
        f"B   /   Native XY    +    Z {z}    X {x - HALF}-{x + HALF}    Y {y - HALF}-{y + HALF}    +    X right, Y down    +    One 9.362 um slice",
        23,
    )
    for px, color, label in (
        (1320, GREEN, "Intact"),
        (1500, ORANGE, "Repaired surface"),
    ):
        d.rectangle((px, 618, px + 36, 644), fill=INK)
        d.line((px + 4, 631, px + 32, 631), fill=color, width=5)
        text(px + 48, 617, label, 22)
    for col, (k, title) in enumerate(METHODS.items()):
        left = 32 + 452 * col
        text(left, 124, title, 27)
        if col:
            text(
                left + 215, 128, f"RMSE {row['geometry'][k]['rmse']:.2f} vox", 20, MUTED
            )
        a = gray(surfaces[k], sw).resize((WIDTH, WIDTH), Image.Resampling.BICUBIC)
        picture.paste(a, (left, 160))
        picture.paste(line_panel(display, curves, x, y, k), (left, 660))
    text(
        32,
        1112,
        "Same slice in each column. Orange covers green where the surfaces agree. Curves intersect the bilinear mesh at the selected Z.",
        22,
    )
    text(
        32,
        1153,
        "Vesuvius Challenge   /   20250728140407    +    CC BY-NC 4.0    +    Artificial masks. Visual inspection cannot establish sheet identity or text.",
        21,
        MUTED,
    )
    picture.save(out / f"{idx:02}.png")
    display.resize((580, 580), Image.Resampling.NEAREST).save(out / f"{idx:02}-xy.png")
    return {
        "index": idx,
        "xyz": [x, y, z],
        "uv": [u, v],
        "surface_window": sw,
        "ct_window": cw,
    }


def build(out, batch=BATCH):
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    lock = DOC / "t2-inputs.sha256"
    cached, sealed = checked(CACHE, lock), checked(batch, batch / "manifest.sha256")
    names = [line.split("  ")[1] for line in lock.read_text().splitlines()]
    (mesh,) = [n.rsplit("/", 1)[0] for n in names if n.endswith("tifxyz/meta.json")]
    (volume,) = [
        n.rsplit("/", 2)[0]
        for n in names
        if "/volumes/" in n and n.endswith("/0/.zarray")
    ]
    spec = json.loads(cached(volume + "/0/.zarray").read_text())
    required = {
        "chunks": [128] * 3,
        "dtype": "|u1",
        "order": "C",
        "dimension_separator": "/",
        "compressor": None,
        "filters": None,
        "zarr_format": 2,
    }
    if any(spec[k] != v for k, v in required.items()):
        raise ValueError("Unknown CT layout")
    pitch = np.array(json.loads(cached(mesh + "/meta.json").read_text())["scale"])[::-1]
    planes = []
    for axis in "xyz":
        with Image.open(cached(f"{mesh}/{axis}.tif")) as plane:
            planes.append(np.asarray(plane))
    grids = {"intact": np.stack(planes, axis=-1)}
    audit = json.loads(sealed("reports/centering.json").read_text())
    metrics = json.loads(sealed("reports/metrics.json").read_text())
    plan = json.loads((DOC / "t2-sites.json").read_text())
    rows = metrics["sites"]
    if (
        metrics["revision"] != 2
        or audit["centered"] != metrics["control"]
        or [{key: r[key] for key in plan[0]} for r in rows] != plan
        or len(rows) != 9
    ):
        raise ValueError("Changed centered study")
    with np.load(sealed("predictions/geometry.npz"), allow_pickle=False) as archive:
        grids.update({k: archive[k] for k in METHODS if k != "intact"})
    stacks = {}
    for k in METHODS:
        folder = "control" if k == "intact" else "predictions"
        a = np.load(
            sealed(f"{folder}/{k}-stack.npy"), mmap_mode="r", allow_pickle=False
        )
        if a.shape != (28, 1024, 1024) or a.dtype != np.uint8:
            raise ValueError("Bad slab")
        stacks[k] = a
    out.mkdir(parents=True)
    records = [
        plate(out, r, grids, stacks, cached, volume, audit["phase_yx"], pitch)
        for r in rows
    ]
    meta = {
        "batch_sha256": sha(batch / "manifest.sha256"),
        "inputs_sha256": sha(lock),
        "volume": volume,
        "mesh": mesh,
        "sites": records,
    }
    (out / "sections.json").write_text(json.dumps(meta, indent=2) + "\n")
    (out / "index.html").write_text(PAGE, encoding="utf-8")
    files = sorted(out.iterdir())
    (out / "manifest.sha256").write_text(
        "".join(f"{sha(p)}  {p.name}\n" for p in files)
    )
    print(out / "index.html", sha(out / "manifest.sha256"))


PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>纸面与断层 · PHerc. 139</title>
<style>
body{margin:20px auto;width:min(96%,1600px);background:#f9f8f3;color:#142e38;font:16px/1.6 system-ui,sans-serif}
h1{margin:0;font:normal clamp(26px,3vw,40px) Georgia,serif}
p{margin:8px 0}nav{display:flex;gap:6px;flex-wrap:wrap;align-items:center;margin:14px 0}
button,a{font:inherit;color:#135960}button{border:1px solid #8ca4a7;background:white;padding:5px 12px;cursor:pointer}
button[aria-pressed=true]{background:#142e38;color:white}img{display:block;width:100%;height:auto}
nav a{margin-left:auto}main{overflow:auto}main img{min-width:960px}#raw{max-width:580px;margin:auto}
@media(max-width:780px){nav{gap:4px}button{padding:5px 8px}nav a{margin:0}}
</style>
<h1>纸面与断层 · PHerc. 139</h1>
<p>同一张 w035 T2 纸面上的九处人工遮挡。完整网格用于比较，无法据此认证纸层身份或文字。点选编号切换，窄屏可左右滑动查看四列。</p>
<nav><span>遮挡编号</span><a id="open" href="00.png">打开原图 ↗</a>　<a id="plain" href="00-xy.png">查看无叠线切片 ↗</a></nav>
<main><img id="plate" src="00.png" alt="四列展开表面与同位 XY 断面对比"></main>
<p>上排为校准后表面栈第 12 至 15 层的平均值，沿法向间隔 9.362 微米。下排取完整中心节点最近的整数 Z，显示同一张原始 CT 单层，厚度 9.362 微米。绿色为完整网格与该平面的交线，橙色为补后交线，重合时橙色在上。两排各自以该孔共用的第 1 至 99 百分位显示，物理视野不同。</p>
<p>CT 取自 Vesuvius Challenge，CC BY-NC 4.0。RMSE 为每孔被遮挡节点的三维坐标均方根误差，单位为体素。<a href="sections.json">坐标、灰度范围及来源</a></p>
<script>
const nav=document.querySelector("nav"),link=document.getElementById("open");
for(let i=0;i<9;i++){
 const b=document.createElement("button"),s="0"+i;
 b.textContent=s;b.setAttribute("aria-pressed",i===0);
 b.onclick=()=>{for(const t of nav.querySelectorAll("button"))t.setAttribute("aria-pressed",t===b);
 document.getElementById("plate").src=link.href=s+".png";document.getElementById("plain").href=s+"-xy.png"};
 nav.insertBefore(b,link);
}
</script></html>"""


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--batch", type=Path, default=BATCH)
    build(**vars(cli.parse_args()))
