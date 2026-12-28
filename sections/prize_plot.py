"""Draw the numeric XY separation trace without any scan data or geometry."""

import json
import sys
from pathlib import Path


def plot(rows):
    if len(rows) != 144 or [r[0] for r in rows] != list(range(3031, 3175)):
        raise ValueError("incomplete slice range")
    if [r[0] for r in rows if r[1] > 10] != [3157, 3158, 3159] or max(
        r[1] for r in rows
    ) != 23.54102:
        raise ValueError("wrong trace")
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 374" role="img" aria-labelledby="head desc">',
        '<title id="head">PHerc. 814 gap 25. XY contour disagreement</title>',
        '<desc id="desc">Three of 144 planes exceed ten voxels. At Z 3159 the contours differ by 23.54 voxels. The difference alone cannot prove which patch follows the sheet.</desc>',
        '<rect width="1000" height="374" fill="#101e28" rx="14"/>',
        '<g font-family="Arial, sans-serif" fill="#eef6f6">',
    ]

    def text(x, y, s, sz, fill="#eef6f6", weight=400, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{sz}" fill="{fill}" font-weight="{weight}" text-anchor="{anchor}">{s}</text>'
        )

    text(38, 40, "PHerc. 814   /   GAP 25", 16, "#71d9c2", 700)
    text(38, 78, "Where the two repairs disagree", 30, weight=700)
    text(38, 109, "Peak XY contour distance per CT section, in voxels", 17, "#bbced7")
    text(964, 44, "23.54 voxels", 29, "#ffb878", 700, "end")
    text(964, 74, "Maximum at Z 3159", 17, "#ffcf9d", 400, "end")
    x = lambda z: 74 + (z - 3031) * 6.12
    y = lambda v: 294 - 6.7 * v
    for v in [0, 5, 10, 15, 20]:
        c = "#efae70" if v == 10 else "#395362"
        svg.append(f'<path d="M70 {y(v)} H954" stroke="{c}" stroke-dasharray="5 3"/>')
        text(55, y(v) + 5, str(v), 15, "#c5d3d8", 400, "end")
    for z, val in rows:
        if not 0 <= val <= 24:
            raise ValueError("invalid distance")
        c = "#ffb878" if val > 10 else "#72d9c2"
        svg.append(
            f'<path d="M{x(z):.2f} 294 V{y(val):.2f}" stroke="{c}" stroke-width="4.3"/>'
        )
    text(84, 218, "Review threshold", 15, "#ffc993")
    text(835, 140, "Z 3157–3159", 17, "#ffcf9d", 700, "end")
    svg.append('<path d="M842 135 H855 L863 144" stroke="#ffcf9d" fill="none"/>')
    for z in (3031, 3055, 3079, 3103, 3127, 3151, 3174):
        text(x(z), 319, str(z), 15, "#c5d3d8", 400, "middle")
    text(
        38,
        353,
        "144 sections   /   3 above threshold   /   Check the neighboring CT slices before export.",
        16,
        "#c5d3d8",
    )
    svg.append("</g></svg>")
    return "\n".join(svg) + "\n"


if __name__ == "__main__":
    folder = Path(__file__).resolve().parent
    if (folder / "docs/prize").is_dir():
        folder = folder / "docs/prize"
    if len(sys.argv) > 1:
        data = json.loads(Path(sys.argv[1]).read_text())["814-25"]
        (folder / "trace.json").write_text(json.dumps([r[2:4] for r in data]) + "\n")
    svg = plot(json.loads((folder / "trace.json").read_text()))
    if len(sys.argv) > 1:
        (folder / "trace.svg").write_text(svg)
    elif svg != (folder / "trace.svg").read_text():
        raise ValueError("plot changed")
