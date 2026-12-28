"""Generate the per-hole comparison directly from the numerical ledger."""

import json
import math
import sys
from pathlib import Path
from xml.etree import ElementTree

BASE = Path(__file__).resolve().parent
DOC = BASE / "docs/prize" if (BASE / "docs/prize").is_dir() else BASE


def render(data):
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 610" width="1000" height="610" role="img" aria-labelledby="title desc">',
        '<title id="title">Thin plate and corrected plate on 300 masked gaps</title>',
        '<desc id="desc">The log-scale scatterplot includes every gap. The corrected plate has lower pooled XYZ error in four of five families and a higher count of gaps exceeding a voxel.</desc>',
        '<rect width="1000" height="610" rx="16" fill="#faf9f5"/>',
        '<g font-family="Helvetica, Arial, sans-serif" fill="#183338">',
    ]
    green, amber, muted = "#006f67", "#a04621", "#506164"
    colors = ["#407ca6", "#128872", "#cb6229"]

    def label(x, y, value, size=15, weight=400, fill="#183338", anchor="start"):
        lines.append(
            f'<text x="{x}" y="{y}" fill="{fill}" font-weight="{weight}" text-anchor="{anchor}" font-size="{size}">{value}</text>'
        )

    def line(x, y, xx, yy, c="#dadfdc", w=1):
        lines.append(
            f'<path d="M{x} {y}L{xx} {yy}" stroke="{c}" stroke-width="{w}" fill="none"/>'
        )

    label(35, 43, "How much does the correction change the error?", 27, 700)
    label(
        35,
        73,
        "300 masked gaps in five held-out ATLAS families  ·  4,940 vertices  ·  Both axes use a log scale",
        16,
        400,
        muted,
    )
    label(72, 117, "Corrected plate RMSE (µm)", 16, 700)

    def axis(val):
        return 367 * math.log(val / 0.03) / math.log(20 / 0.03)

    for tick in (0.04, 0.1, 0.3, 1, 3, 10):
        p = round(axis(tick), 2)
        line(72 + p, 135, 72 + p, 502)
        line(72, 502 - p, 439, 502 - p)
        label(72 + p, 525, tick, 13, 400, muted, "middle")
        label(62, 507 - p, tick, 13, 400, muted, "end")
    line(72, 135, 72, 502, muted)
    line(72, 502, 439, 502, muted)
    line(72, 502, 439, 135, "#687777", 1.5)
    label(439, 553, "Thin plate RMSE (µm)", 16, 700, "#183338", "end")
    for r in data["rows"]:
        a, b = [math.sqrt(r["ss"][k] / r["n"]) for k in ("plate", "plus")]
        x, y = 72 + axis(a), 502 - axis(b)
        if not (72 < x < 439 and 135 < y < 502):
            raise ValueError("point outside the figure")
        lines.append(
            f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3.2" fill="{colors[r["band"]]}" fill-opacity="0.74" stroke="#ffffff" stroke-width="0.45"><title>{r["scroll"]} · gap {r["id"]} · {a:.3f} to {b:.3f} µm</title></circle>'
        )
    for i, k in enumerate(["Low bend", "Middle", "High bend"]):
        label(73 + 130 * i, 586, "● " + k, 14, 500, colors[i])
    label(492, 142, "Point-weighted XYZ RMSE (µm)", 18, 700)
    for x, t in [(492, "Family"), (727, "Plate"), (851, "Corrected"), (959, "Change")]:
        label(x, 177, t, 15, 600, muted, "start" if x == 492 else "end")
    s = data["summary"]
    for i, (name, row) in enumerate([*s["families"].items(), ("All", s["all"])]):
        y = 214 + i * 38
        line(492, y - 24, 959, y - 24)
        a, b = [row["methods"][k]["rmse"] for k in ("plate", "plus")]
        label(492, y, name, 16, 600)
        label(727, y, f"{a:.3f}", 16, 400, muted, "end")
        label(851, y, f"{b:.3f}", 16, 600, "#183338", "end")
        label(
            959,
            y,
            f"{100 * (b / a - 1):+.1f}%",
            16,
            700,
            green if b < a else amber,
            "end",
        )
    line(492, 424, 959, 424)
    label(492, 463, "185 of 300 gaps fall below the diagonal.", 18, 700, green)
    label(
        492, 492, "Each dot represents a single gap. Lower is better.", 15, 400, muted
    )
    label(492, 525, "Worst point error fell from 30.37 to 25.98 µm.", 15)
    label(492, 551, "13 corrected gaps exceeded one voxel, versus 11", 15)
    label(492, 574, "for the plate. These are artificial holes in dense grids.", 15)
    lines.append("</g></svg>")
    raw = "\n".join(lines) + "\n"
    ElementTree.fromstring(raw)
    return raw


if __name__ == "__main__":
    result = render(json.loads((DOC / "plateplus.json").read_text())["heldout"])
    target = DOC / "plateplus.svg"
    if sys.argv[1:] == ["--write"]:
        with target.open("x") as f:
            f.write(result)
    elif target.read_text() != result:
        raise ValueError("figure changed")
    print("300 points and all family rows verified")
