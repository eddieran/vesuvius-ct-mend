"""Compare candidate TIFXYZ patches with the same CT and withheld geometry.

Only visualization uses the withheld coordinates. All CT panels are sampled
directly from the supplied volume, without ink inference or texture synthesis.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import map_coordinates

PAPER, INK, NOTE = "#faf9f5", "#18282d", "#47575b"
REF, EST, GAP = "#51f7fa", "#ff9658", "#ffcc5c"
# A sequential navy-to-yellow scale. Unscored nodes use a separate neutral.
PALETTE = np.array([[19, 33, 65], [39, 82, 133], [30, 140, 160],
                    [91, 191, 165], [238, 220, 96], [255, 245, 177]])
PANEL, GUTTER, LEFT, MARGIN = 436, 20, 248, 44


@lru_cache(None)
def _font(size, bold=False):
    for name in ("DejaVuSans" + ("-Bold" if bold else "") + ".ttf",
                 "/System/Library/Fonts/Supplemental/Arial" + (" Bold" if bold else "") + ".ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


def _text(draw, x, y, text, size=21, bold=False, color=INK, width=None, anchor="lm"):
    while width and size > 10 and draw.textlength(text, font=_font(size, bold)) > width:
        size -= 1
    draw.text((x, y), text, font=_font(size, bold), fill=color, anchor=anchor)


def _colors(values):
    x = np.linspace(0, 1, len(PALETTE))
    return np.stack([np.interp(values, x, channel) for channel in PALETTE.T], axis=-1).astype("u1")


def _gray(data, low, high):
    img = np.nan_to_num(np.clip((data-low) * (255/max(1, high-low)), 0, 255))
    rgb = np.repeat(img[:, :, None].astype("u1"), 3, axis=-1)
    rgb[~np.isfinite(data)] = [223, 227, 227]
    return Image.fromarray(rgb)


def _render(ct, points, uv):
    """Bilinear mesh positions, trilinear CT, three unit-spaced samples."""
    xyz = np.stack([map_coordinates(ch, uv, order=1) for ch in points.transpose(2, 0, 1)], axis=-1)
    n = np.cross(*np.gradient(xyz, axis=(0, 1)))
    n /= np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-12)
    slab = [map_coordinates(ct, (xyz + t*n).transpose(2, 0, 1)[::-1], output=np.float32,
                            order=1, cval=np.nan) for t in (-1, 0, 1)]
    return xyz, np.mean(slab, axis=0)


def _segments(xyz, z):
    """Intersect the dense mesh with z, tessellating each crossing quad."""
    pos = xyz[:, :, 2] >= z
    i, j = np.where((pos[:-1, :-1] != pos[:-1, 1:]) |
                    (pos[:-1, :-1] != pos[1:, :-1]) |
                    (pos[:-1, :-1] != pos[1:, 1:]))
    q = np.stack((xyz[i, j], xyz[i, j+1], xyz[i+1, j+1], xyz[i+1, j]), axis=1)
    tri = np.concatenate((q[:, (0, 1, 2)], q[:, (0, 2, 3)]))
    nxt = np.roll(tri, 1, axis=1)
    cut = (tri[:, :, 2] >= z) != (nxt[:, :, 2] >= z)
    a, b = tri[cut], nxt[cut]
    t = ((z - a[:, 2]) / (b[:, 2] - a[:, 2]))[:, None]
    return (a[:, :2] + t*(b[:, :2]-a[:, :2])).reshape(-1, 2, 2)


def _overlay(base, segments, line_ref, micron_per_px):
    """Solid estimate and dashed reference, on the same fixed XY plane."""
    scale = 3
    img = base.resize(tuple(scale*n for n in base.size), Image.Resampling.NEAREST)
    d = ImageDraw.Draw(img)
    for lines, color, dashed in ((segments, EST, False), (line_ref, REF, True)):
        if not len(lines):
            continue
        # Project dashes on the long axis of this trace, shared across panels.
        axis = np.argmax(np.ptp(lines.reshape(-1, 2), axis=0))
        if dashed:
            lines = lines[np.mod(lines[:, 0, axis], 17) < 9]
        for thickness, paint in ((4, "#15212b"), (2.5, color)):
            for segment in lines:
                d.line(tuple((segment.ravel() + .5)*scale), fill=paint, width=round(thickness*scale))
    img = img.resize(base.size, Image.Resampling.LANCZOS)
    d = ImageDraw.Draw(img)
    bar = min([10, 20, 50, 100, 200, 500, 1000, 2000],
              key=lambda length: abs(length / micron_per_px - 96))
    w = round(bar/micron_per_px)
    y = img.height - 17
    label = f"{bar} µm" if bar < 1000 else f"{bar//1000} mm"
    d.rectangle((10, y-33, max(104, 25+w), y+9), fill="#15212b")
    _text(d, 17, y-17, label, 18, True, "white")
    d.line((17, y, 17+w, y), fill="white", width=4)
    return img


def _section(ct, reference, mask, origin, micron):
    # Use only the reference geometry to select the slice and field of view.
    hidden = reference[mask]
    z = int(np.rint(np.median(hidden[:, 2])))
    if not 0 <= z < len(ct):
        raise ValueError("Reference plane outside CT")
    order = [0, 1] if np.ptp(hidden[:, 0]) >= np.ptp(hidden[:, 1]) else [1, 0]
    center = (hidden.min(axis=0) + hidden.max(axis=0))[order]/2
    span = np.ptp(hidden[:, order], axis=0) + 48
    # Recenter the short axis on the actual intersection, which can differ
    # substantially from the projected footprint of a tilted sheet.
    trace = _segments(reference, z).reshape(-1, 2)[:, order]
    if len(trace):
        center[1] = (trace[:, 1].min() + trace[:, 1].max())/2
        span[1] = np.ptp(trace[:, 1]) + 48
    width = max(span[0], span[1]*1.25)
    height = int(PANEL * np.clip(span[1]/width, .50, .8))
    step = width / PANEL
    extent = (np.array([PANEL, height])-1)*step
    room = np.array(ct.shape[:0:-1])[order] - 1 - extent
    offset = np.where(room >= 0, np.clip(center - extent/2, 0, room), room/2)
    y, x = np.indices((height, PANEL))
    points = np.stack((x, y), axis=-1)*step + offset
    data = map_coordinates(ct[z], points[:, :, order].transpose(2, 0, 1)[::-1],
                           order=1, output=np.float32, cval=np.nan)
    lo, hi = np.rint(np.nanpercentile(data, [1, 99.5]))
    view = _gray(data, lo, hi)

    def project(surface):
        return (_segments(surface, z)[:, :, order] - offset)/step

    axes = "XY" if order[0] == 0 else "YX"
    info = [f"Z = {z+origin[0]:g}", f"+{axes[0]} right   +{axes[1]} down",
            f"Gray {lo:.0f} to {hi:.0f}"]
    return view, project, micron*step, info


def make_plate(path, title, ct, origin, mask, methods, micron):
    """Render a four-column PNG. Volume and origin are ZYX, point grids XYZ."""
    mask = np.asarray(mask, dtype=bool)
    origin = np.asarray(origin)
    points = [np.asarray(p, dtype=float)-origin[::-1] for p in methods.values()]
    if (len(points) != 4 or not mask.any() or micron <= 0 or
            any(p.shape != (*mask.shape, 3) or not np.isfinite(p).all() for p in points)):
        raise ValueError("Expected a mask and four complete, aligned XYZ grids")
    ref = points[0]
    section, project, spacing, info = _section(ct, ref, mask, origin, micron)
    # Same material coordinates and node count per displayed unit for every panel.
    nodes = np.argwhere(mask)
    center = (nodes.max(axis=0) + nodes.min(axis=0))/2
    spans = np.ptp(nodes, axis=0) + 3
    size = np.rint(spans * PANEL / max(spans)).astype(int)
    uv = (np.indices(size) + .5) * (spans/size)[:, None, None] + (center - spans/2)[:, None, None]
    footprint = map_coordinates(mask.astype("u1"), uv, order=0)
    rendered = [_render(ct, mesh, uv) for mesh in points]
    lo, hi = np.rint(np.nanpercentile(rendered[0][1], [1, 99]))
    lines = [project(s) for s, _ in rendered]
    errors = [np.linalg.norm(p-ref, axis=2) for p in points]
    ceiling = max(1, int(np.ceil(max(e[mask].max() for e in errors))))
    width = LEFT + 4*PANEL + 3*GUTTER + MARGIN
    a, b = 162, 162+section.height+GUTTER
    row_height = max(size[0], 210)
    c = b + row_height + GUTTER
    stats = c + row_height + 32
    page = Image.new("RGB", (width, stats+157), PAPER)
    draw = ImageDraw.Draw(page)
    _text(draw, MARGIN, 47, title, 40, True, width=width-680)
    _text(draw, width-MARGIN, 48, f"{mask.sum()} withheld nodes    /    {micron:g} µm per voxel",
          23, False, NOTE, anchor="rm")
    draw.line((MARGIN, 91, width-MARGIN, 91), fill=INK, width=3)

    def side(y, label, details):
        _text(draw, MARGIN, y+17, label, 26, True, width=LEFT-MARGIN-15)
        for k, name in enumerate(details):
            _text(draw, MARGIN, y+56+29*k, name, 19, False, NOTE, width=LEFT-MARGIN-15)

    side(a, "A    CT section", info)
    side(b, "B    Surface CT", ["Mesh frame", "Mean at -1, 0, +1", "voxel along normal",
                                   f"Gray {lo:.0f} to {hi:.0f}"])
    side(c, "C    3D error", ["Euclidean distance", "at hidden nodes"])
    for i, (text, color, y) in enumerate([("Reference", REF, a+146), ("Repair", EST, a+180),
                                         ("Mask edge", GAP, b+183)]):
        draw.rectangle((MARGIN, y-12, MARGIN+40, y+12), fill=INK)
        for x0, x1 in ([(4, 16), (24, 36)] if not i else [(4, 36)]):
            draw.line((MARGIN+x0, y, MARGIN+x1, y), fill=color, width=3)
        _text(draw, MARGIN+50, y, text, 19, color=NOTE)
    bar = _colors(np.linspace(0, 1, 166)[None, :])
    page.paste(Image.fromarray(bar).resize((166, 17)), (MARGIN, c+117))
    _text(draw, MARGIN, c+155, "0", 19)
    _text(draw, MARGIN+166, c+155, f"{ceiling} vox", 19, anchor="rm")
    _text(draw, MARGIN, stats, "3D RMSE", 22, True)
    _text(draw, MARGIN, stats+37, "Peak   /   >4 vox", 19, color=NOTE)

    for i, (name, error) in enumerate(zip(methods, errors, strict=True)):
        x = LEFT + i*(PANEL+GUTTER)
        _text(draw, x+PANEL/2, 128, name, 28, True, width=PANEL-20, anchor="mm")
        panel = _overlay(section, lines[i] if i else [], lines[0], spacing)
        page.paste(panel, (x, a))
        face = _gray(rendered[i][1], lo, hi)
        edge = np.zeros_like(footprint)
        for axis in (0, 1):
            edge |= footprint != np.roll(footprint, 1, axis=axis)
        edge |= np.roll(edge, -1, axis=0) | np.roll(edge, -1, axis=1)
        face.paste(GAP, (0, 0, *face.size), Image.fromarray(edge*255))
        dx = x + (PANEL - size[1])//2
        dy = (row_height - size[0])//2
        page.paste(face, (dx, b+dy))
        cells = _colors(map_coordinates(error, uv, order=0)/ceiling)
        cells[footprint == 0] = (227, 230, 227)
        page.paste(Image.fromarray(cells), (dx, c+dy))
        e = error[mask]
        center_x = x + PANEL/2
        _text(draw, center_x, stats, f"{np.mean(e*e)**.5:.3f} vox" if i else "Held out",
              25, True, anchor="mm")
        desc = f"{e.max():.2f} vox    /    {(e>4).sum()} nodes" if i else "Reference geometry"
        _text(draw, center_x, stats+37, desc, 21, color=NOTE, anchor="mm")
    draw.line((MARGIN, stats+75, width-MARGIN, stats+75), fill="#abb2af", width=2)
    _text(draw, MARGIN, stats+113, "Vesuvius Challenge   /   CT Scans of Herculaneum Papyri   /   CC BY-NC 4.0",
          19, color=NOTE)
    _text(draw, width-MARGIN, stats+113, "Artificial gap in a published mesh. No ink inference.",
          19, color=NOTE, anchor="rm")
    page.save(Path(path), format="PNG")
