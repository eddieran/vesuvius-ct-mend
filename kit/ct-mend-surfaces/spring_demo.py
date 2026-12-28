"""Reproduce three PHerc. 814 proposals and their elastic alternatives."""

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import spring_review as review
import spring_sections as sections
from sources import BUCKET, CACHE, prepare, sha

DOC = HERE / "docs/profiles"
gallery = sections.gallery
gm = gallery.gm
CSS = """body{max-width:1180px;margin:20px auto;background:#f8f7f2;color:#172f33;padding:0 16px;font:16px/1.6 system-ui,sans-serif}
h1{font:500 32px Georgia,serif}section{border-top:1px solid #94a4a5;padding:20px 0 24px}
h2{margin:0;font-size:20px}label{padding:6px;cursor:pointer}input{accent-color:#145d51}
.planes{display:grid;gap:10px;grid-template-columns:repeat(3,minmax(0,1fr));margin-top:12px}
figure{margin:0}figure a{display:block;position:relative}img{width:100%;display:block;height:auto}
.candidate,.spring{position:absolute;inset:0}
.toggle-a:not(:checked)~.planes .candidate,.toggle-b:not(:checked)~.planes .spring{display:none}
@media(max-width:680px){.planes{grid-template-columns:1fr}section{padding:15px 0}}"""


def assets(online):
    lock = DOC / "demo.sha256"
    spec = DOC / "demo.json"
    if (
        sha(lock) != "43d551e33a2e5086c748d5969990c0c0066e22e3bfb6a17edb6a2970d08af77c"
        or sha(spec)
        != "466a8893ab75b79567dcbd303d741b5cf54b5194545e9f3133eb249ebca14bed"
    ):
        raise ValueError("Unexpected PHerc. 814 configuration")
    plan = json.loads(spec.read_text())
    keys = [line.split("  ", 1)[1] for line in lock.read_text().splitlines()]
    if (
        len(keys) != len(set(keys))
        or len(keys) != plan["count"]
        or any(not (CACHE / k).resolve().is_relative_to(CACHE.resolve()) for k in keys)
    ):
        raise ValueError("Unusable input path")
    prepare([(k, BUCKET + k, 2**21) for k in keys], lock, online)
    return plan, CACHE / plan["mesh"], CACHE / plan["volume"]


def card(i, nodes, peak, levels, ct, elastic, zh=False):
    name = f"{i:02}"
    heading = (
        f"缺口 {name}　·　{nodes} 点　·　最大分歧 {peak:.3f} 体素"
        if zh
        else f"Gap {name} · {nodes} vertices · peak disagreement {peak:.3f} voxels"
    )
    a, b = (
        ("候选面（橙）", "弹性参照（紫）")
        if zh
        else ("CT Mend (orange)", "Elastic fit (purple)")
    )
    html = f"""<section id="gap-{name}"><h2>{heading}</h2>
<input class="toggle-a" id="a{name}" type="checkbox" checked><label for="a{name}">{a}</label>
<input class="toggle-b" id="b{name}" type="checkbox" checked><label for="b{name}">{b}</label>
<div class="planes">"""
    for plane, axis, level in zip(("XY", "XZ", "YZ"), "ZYX", levels, strict=True):
        stem = f"{ct}-{plane}"
        variant = f"{elastic}-{plane}"
        html += f'''<figure><figcaption>{plane} · {axis} {level}</figcaption><a href="{stem}.png">
<img src="{stem}.png" alt="PHerc. 814 / {name} / {plane}">
<img class="candidate" src="{stem}-lines.png" alt="{a}">
<img class="spring" src="{variant}.svg" alt="{b}"></a></figure>'''
    return html + "</div></section>"


def demo(out, online=False):
    gm.outside(out, CACHE, DOC)
    plan, mesh, volume = assets(online)
    folder = out / "review"
    report = gm.plan(mesh, volume, folder, [s["at"] for s in plan["sites"]])
    alerts = review.review(mesh, folder)
    if alerts["warn_ids"] != [2, 3] or alerts["legacy_warn_ids"] != []:
        raise ValueError("Different flags")
    grid, _, _, size, step, sep = gm.inspect(mesh, volume)
    scan = gallery.Sections(volume, size, step, sep, report)
    imgs = out / "sections"
    imgs.mkdir()
    html = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; img-src 'self' file:">
<title>CT Mend · PHerc. 814</title><style>{CSS}</style>
<h1>CT Mend · PHerc. 814</h1><p>Compare two estimates at three natural gaps.
Teal marks unchanged triangles. Switch off both layers to inspect the scan. Click a section to view it alone.
The peak is over the entire gap, so it can lie outside these planes.</p>
<p>The all-fit check flags 11 and 16. The earlier screen flagged none here.
The two alerts were chosen after review. No ground truth exists for these gaps.
Check neighboring slices before any use. The plan renumbers 07, 11, 16 as 1, 2, 3. This demo never exports a grid.</p>"""
    evidence = []
    for expected, row, record in zip(
        plan["sites"], report["rows"], alerts["rows"], strict=True
    ):
        if not row["accepted"] or any(
            expected[k] != row[k] for k in ("at", "nodes", "proposal_sha256")
        ):
            raise ValueError("Different candidate")
        result = gallery.make_site(grid, folder, row, scan, imgs)
        if result["known"] != [193**2] * 3:
            raise ValueError("Missing section data")
        surface, mask, center, _, _ = gallery.patch(grid, folder, row, size)
        other, info = sections.fit(surface, mask, result["elastic"])
        if info != record["elastic"]:
            raise ValueError("Different elastic fit")
        stem = str(row["id"])
        for name, axes in zip(("XY", "XZ", "YZ"), gallery.PLANES, strict=True):
            edges = sections.lines(other, mask, axes, center, 96)
            (imgs / f"{stem}-{name}.svg").write_text(
                sections.svg(edges, sections.COLORS["spring"])
            )
        evidence.append(dict(result, original_id=expected["id"], check=info))
        html += card(
            expected["id"],
            row["nodes"],
            info["peak"],
            center[::-1],
            "sections/" + stem,
            "sections/" + stem,
        )
        print(expected["id"], row["nodes"], round(info["peak"], 6), record["status"])
    html += "<footer>Giorgio Angelotti et al. · Vesuvius Challenge · CC BY-NC 4.0 · Local CT sections and computed overlays. See ct-mend-grid/NOTICE.md.</footer></html>"
    gm.save(out / "evidence.json", evidence)
    gm.save(out / "alerts.json", alerts)
    (out / "index.html").write_text(html)
    print("Open", out / "index.html")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--online",
        action="store_true",
        help="Fetch 78 pinned public objects only if missing or corrupt",
    )
    demo(**vars(parser.parse_args()))
