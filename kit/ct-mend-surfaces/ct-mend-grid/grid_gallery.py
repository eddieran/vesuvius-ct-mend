"""Local CT inspection of a grid_mend plan. Never select or export automatically."""

import argparse
import json
import re
from itertools import pairwise, product
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import grid_mend as gm
import grid_review

# Plane coordinates in XYZ. First axis points right, second points down.
PLANES = ((0, 1, 2), (0, 2, 1), (1, 2, 0))
SIDE = 800


class Sections:
    def __init__(self, root, size, step, sep, review):
        self.root = root / "0"
        self.size, self.step, self.sep = size, step, sep
        self.hashes = review["tile_sha256"]
        self.absent = set(review["missing"])
        self.seen = {}

    def plane(self, center, radius, axes):
        """Read only intersecting native ZYX chunks. Missing context stays NaN."""
        u, v, k = (2 - i for i in axes)
        c = np.asarray(center)[::-1]
        lo, hi = c - radius, c + radius + 1
        lo[k], hi[k] = c[k], c[k] + 1
        out = np.full(hi - lo, np.nan, dtype="f")
        a, b = np.maximum(lo, 0), np.minimum(hi, self.size)
        for ix in product(
            *(range(i, j + 1) for i, j in zip(a // self.step, (b - 1) // self.step))
        ):
            key = self.sep.join(map(str, ix))
            path = self.root / key
            if key in self.absent or not path.is_file():
                self.seen[key] = None
                continue
            if key not in self.seen:
                h = gm.mend.checksum(path)
                if (
                    h != self.hashes.get(key, h)
                    or path.stat().st_size != self.step.prod()
                ):
                    raise ValueError("Changed or truncated CT chunk " + key)
                self.seen[key] = h
            start = self.step * ix
            p, q = np.maximum(start, a), np.minimum(start + self.step, b)
            data = np.memmap(path, dtype="u1", mode="r", shape=tuple(self.step))
            out[tuple(map(slice, p - lo, q - lo))] = data[
                tuple(map(slice, p - start, q - start))
            ]
        return out.transpose(k, v, u)[0]


def segments(grid, mask, axes, level):
    """Intersect both triangles per cell, using CT Mend's anti-diagonal split."""
    u, v, k = axes
    ids = np.arange(mask.size).reshape(mask.shape)
    a, b, c, d = ids[:-1, :-1], ids[1:, :-1], ids[:-1, 1:], ids[1:, 1:]
    triangles = np.stack(((a, b, c), (d, c, b)), axis=-1).reshape(3, -1).T
    xyz = grid.reshape(-1, 3)[triangles].astype(float)
    use = (
        (xyz >= 0).all((1, 2))
        & (xyz[:, :, k].min(1) <= level)
        & (xyz[:, :, k].max(1) >= level)
    )
    for tri, changed in zip(xyz[use], mask.ravel()[triangles[use]].any(1)):
        hits = []
        for p, q in zip(tri, np.roll(tri, -1, axis=0)):
            if p[k] == level:
                hits.append(p)
            elif (p[k] - level) * (q[k] - level) < 0:
                hits.append(p + (q - p) * ((level - p[k]) / (q[k] - p[k])))
        if len(hits) == 3:
            hits.append(hits[0])
        for start, end in pairwise(hits):
            yield bool(changed), start[[u, v]], end[[u, v]]


def overlay(grid, mask, axes, center, radius):
    offset = np.array(center)[list(axes[:2])] - radius - 0.5
    pic = Image.new("RGBA", (SIDE, SIDE))
    draw = ImageDraw.Draw(pic)
    hits = list(segments(grid, mask, axes, center[axes[2]]))
    for changed, color in enumerate(("#3effc1", "#ff923f")):
        for flag, p, q in hits:
            if flag == changed:
                pair = (np.array([p, q]) - offset) * SIDE / (2 * radius + 1)
                line = [tuple(a) for a in pair]
                draw.line(line, fill="#071823", width=7)
                draw.line(line, fill=color, width=4)
    return pic


def photo(data, low, high):
    valid = np.isfinite(data)
    gray = np.clip(
        (np.where(valid, data, low) - low) * 255 / max(1, high - low), 0, 255
    )
    rgb = np.repeat(gray.astype("u1")[..., None], 3, axis=2)
    img = Image.fromarray(rgb).resize((SIDE, SIDE), Image.Resampling.NEAREST)
    if not valid.all():
        missing = Image.fromarray(~valid).resize((SIDE, SIDE), Image.Resampling.NEAREST)
        stripes = Image.new("RGB", img.size, "#382b46")
        d = ImageDraw.Draw(stripes)
        for i in range(-SIDE, SIDE, 20):
            d.line((i, 0, i + SIDE, SIDE), fill="#865987", width=5)
        img.paste(stripes, mask=missing)
    return img


def patch(grid, review, row, size):
    sl, m = gm.mend.select(grid, row["at"])
    g = grid[sl].copy()
    file = review / f"proposal-{row['id']:03d}.npy"
    if int(m.sum()) != row["nodes"]:
        raise ValueError("Changed mask")
    if row.get("unsupported"):
        if row["accepted"] or file.exists():
            raise ValueError("Unsupported site has a proposal")
    else:
        p = np.load(file, allow_pickle=False)
        if (
            p.shape != (row["nodes"], 3)
            or p.dtype != np.dtype("<f4")
            or gm.digest(p.tobytes()) != row["proposal_sha256"]
            or gm.mend.invalid(p).any()
            or np.any(p >= size[::-1])
            or row["accepted"] != (not row["risk"]["reject"])
            or row["missing"]
        ):
            raise ValueError("Invalid proposal or decision")
        g[m] = p
    # A real knot near the center of the component, not an XYZ average that
    # could fall between layers. Unsupported holes use the nearest visible rim.
    points = np.argwhere(~m if row.get("unsupported") else m)
    at = points[np.linalg.norm(points - np.argwhere(m).mean(0), axis=1).argmin()]
    center = np.rint(g[tuple(at)]).astype(int)
    loc = [int(a.start + b) for a, b in zip(sl, at)]
    return g, m, center, loc, tuple(at)


def make_site(grid, records, row, scan, folder):
    g, mask, center, loc, pivot = patch(grid, records, row, scan.size)
    # Fix the field across sites regardless of how much CT is cached.
    radius = 96
    views = [scan.plane(center, radius, ax) for ax in PLANES]
    valid = np.concatenate([a[np.isfinite(a)] for a in views])
    limits = np.percentile(valid, (1, 99)) if valid.size else np.array([0, 255])
    prefix = str(row["id"])
    for name, ax, raw in zip(("XY", "XZ", "YZ"), PLANES, views):
        path = folder / (prefix + "-" + name)
        photo(raw, *limits).save(str(path) + ".png")
        overlay(g, mask, ax, center, radius).save(str(path) + "-lines.png")
    chart = np.where(mask[..., None], [255, 146, 63], [25, 85, 86]).astype("u1")
    if row.get("unsupported"):
        chart[mask] = [137, 92, 142]
    chart[pivot] = [255] * 3
    Image.fromarray(chart).save(folder / (prefix + "-mask.png"))
    result = {k: row[k] for k in ("at", "nodes", "accepted", "id", "count", "missing")}
    return dict(
        **result,
        unsupported=row.get("unsupported"),
        risk=row.get("risk"),
        v2=row.get("v2"),
        center=center.tolist(),
        pivot=loc,
        radius=radius,
        elastic=grid_review.assess(g, mask) if row["accepted"] else None,
        known=[int(np.isfinite(a).sum()) for a in views],
        window=limits.tolist(),
    )


def build(mesh, volume, review, out):
    gm.outside(out, mesh, volume, review)
    records = gm.verify(review)
    grid, _, stamp, size, step, sep = gm.inspect(mesh, volume)
    if (
        records["input"] != stamp
        or records["separator"] != sep
        or records["chunk_bytes"] != step.prod()
    ):
        raise ValueError("Review inputs changed")
    scan = Sections(volume, size, step, sep, records)
    folder = out / "images"
    folder.mkdir(parents=True)
    rows = []
    for idx, row in enumerate(records["rows"], 1):
        if row["id"] != idx:
            raise ValueError("Unexpected site number")
        rows.append(make_site(grid, review, row, scan, folder))
    if gm.verify(review) != records or gm.identity(mesh, volume) != stamp:
        raise ValueError("Changed inputs")
    match = re.fullmatch(r"PHerc0*(\d+[a-zA-Z]*)", volume.parent.parent.name)
    data = {
        "rows": rows,
        "volume": volume.name,
        "method": stamp["method"],
        "subject": "PHerc. " + match[1] if match else "CT Mend",
        "review": gm.mend.checksum(review / "manifest.sha256"),
    }
    extra = sorted(k for k, h in scan.seen.items() if h and k not in scan.hashes)
    gm.save(out / "evidence.json", dict(**data, ct=scan.seen, extra=extra))
    raw = json.dumps(data, ensure_ascii=True, allow_nan=False).replace("<", r"\u003c")
    (out / "index.html").write_text(PAGE.replace("__DATA__", raw), encoding="utf-8")
    files = sorted(p for p in out.rglob("*") if p.is_file())
    (out / "manifest.sha256").write_text(
        "".join(f"{gm.mend.checksum(p)}  {p.relative_to(out)}\n" for p in files)
    )
    print(
        out / "index.html",
        len(rows),
        "sites",
        sum(r["accepted"] for r in rows),
        "passed 2.1",
        sum(bool(r["elastic"] and r["elastic"]["warn"]) for r in rows),
        "elastic holds",
        gm.mend.checksum(out / "manifest.sha256"),
    )


PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src 'self' file:">
<title>CT Mend · 自然缺口审阅</title>
<style>
*{box-sizing:border-box}body{width:min(95%,1380px);margin:18px auto;background:#faf8f1;color:#152e34;font:15px/1.6 system-ui,sans-serif;font-variant-numeric:tabular-nums}
header,nav,.flex,#ids,footer{display:flex;align-items:center;flex-wrap:wrap;gap:8px}
header,.flex,footer{justify-content:space-between}header,footer{border-bottom:2px solid;padding:9px 0}
h1,h2,p,figure{margin:0}h1{font:normal clamp(26px,3.2vw,40px) Georgia,serif}h2{font-size:19px}
p{margin:6px 0;color:#455e65}small{font-size:13px;color:#52636c}
button,select,input{background:#fffefa;color:inherit;border:1px solid #849697;border-radius:3px;padding:7px 10px;font:inherit}
button,select{cursor:pointer}button:disabled{cursor:default;background:#efebe3;color:#636867}
.yes{color:#006550}.no{color:#a23925}.none{color:#694b7a}.hold{color:#864b03;background:#fff0cc}
#ids{gap:5px;margin:10px 0 16px}#ids button{padding:5px;width:47px}
#ids [aria-pressed=true],#take:not(:disabled){color:white;background:#173942}
#ids [data-picked=true]{box-shadow:inset 0 -4px #26b291}
#views{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px;margin:10px 0}
figcaption{display:flex;justify-content:space-between;align-items:center;font-weight:600;flex-wrap:wrap}
.panel{display:block;position:relative;cursor:zoom-in;background:#372844;width:100%;border:none;padding:0}
.panel img{display:block;width:100%;height:auto}.trace{position:absolute;inset:0}.clean .trace{display:none}
dialog{width:min(95%,910px);border:0;background:#faf8f1}dialog::backdrop{background:#13242ad9}
dialog .panel{cursor:zoom-out}dialog .panel img{margin:auto;width:min(100%,78vh)}
#map{height:74px;width:108px;object-fit:contain;image-rendering:pixelated;background:#e8eee9}
#summary{display:grid;gap:12px;grid-template-columns:108px 1fr;align-items:center;margin:10px 0}
a{color:#065e5a}#pick{margin:14px 0;border-block:1px solid #718287;padding:12px 0}
#args{flex:1;min-width:130px;font-family:monospace}label{cursor:pointer}
@media(max-width:760px){body{font-size:14px;margin-top:5px}#views{grid-template-columns:1fr}#ids button{width:39px}
#summary{grid-template-columns:70px 1fr}#map{width:70px}#args{flex-basis:100%}footer{overflow-wrap:anywhere}}
</style>
<header><h1 id="title"></h1><strong id="totals"></strong><button id="language" lang="en">English</button></header>
<p data-en="Natural gaps have no ground truth. Eligible patches passed numerical checks. Confirm sheet identity across adjacent slices before adoption. This page neither edits the mesh nor sends your selection.">真实缺口没有隐藏真值。放行只表示通过数值检查，采纳前请沿相邻切片核对纸层。当前页面不修改网格，不发送选择。</p>
<nav><select aria-label="筛选" id="mode"><option value="all" data-en="All gaps">全部缺口</option><option value="yes" data-en="Eligible">可选候选</option><option value="hold" data-en="Elastic hold">弹性暂缓</option><option value="no" data-en="Rejected">拒绝</option><option value="none" data-en="Unsolved">无法求解</option><option value="chosen" data-en="Selected">已选</option></select>
<span id="quantity"></span>　<span class="yes" data-en="Green · eligible">绿色可选</span><span class="hold" data-en="Amber · on hold">琥珀色暂缓</span><span class="no" data-en="Red · rejected">红色拒绝</span><span class="none" data-en="Purple · unsolved">紫色无解</span></nav>
<div id="ids"></div>
<section id="detail">
<div class="flex"><h2 id="where"></h2><button id="take"></button></div>
<div id="summary"><img id="map" alt="网格缺口及白色切片定位点"><div><b id="why"></b><p id="stats"></p></div></div>
<div class="flex"><label><input type="checkbox" id="show" checked><span data-en="Show intersections">叠加交线</span></label>
<span data-en="Teal · original mesh　Orange · triangles with proposed vertices　Purple hatching · unknown CT">青绿为原网格，橙色为含补点的三角面，紫色斜纹为未知 CT</span><small data-en="Click a slice to enlarge">点击切片放大</small></div>
<div id="views"></div><p id="loc"></p>
<small data-en="Each view shows one native L0 CT slice. All three share a grayscale window from the 1st to 99th percentiles of available pixels. The first axis points right and the second down. Each mesh cell is split from top right to bottom left. Lines show only triangles intersecting the slice.">每个方向取一层原始 L0 CT，共用可见像素第 1 至 99 百分位灰度范围。第一轴向右，第二轴向下。网格单元按右上至左下对角线分片。图中未穿过该平面的面片没有交线。</small>
</section>
<div class="flex" id="pick"><strong id="n"></strong><input id="args" aria-label="grid_review 可用参数" readonly placeholder="未选择任何孔"><button id="clear" data-en="Clear selection">清空选择</button></div>
<p><span data-en="After local review, append the arguments to">仅在本机复核后，将参数附到</span> <code>grid_review.py MESH VOLUME REVIEW DEST</code><span data-en=". Changing filters preserves selections. Reloading clears them. Rejected sites remain unavailable.">。切换筛选保留选择，刷新页面清空。原始拒绝决定始终保留。</span></p>
<footer><small id="source"></small><small>CT &amp; mesh · Giorgio Angelotti et al. · Vesuvius Challenge · CC BY-NC 4.0 · Locally cropped and windowed</small><a href="evidence.json" data-en="Per-gap data and CT provenance">逐孔数据与 CT 来源</a></footer>
<dialog id="zoom"><div class="flex"><b id="large"></b><button onclick="this.closest('dialog').close()" data-en="Close">关闭</button></div><div id="big"></div><button id="hide" data-en="Toggle overlay">切换叠线</button></dialog>
<script>
const data=__DATA__,rows=data.rows,el=id=>document.getElementById(id),txt=(id,v)=>el(id).textContent=v;
const chosen=new Set(),state=r=>r.unsupported?'none':!r.accepted?'no':r.elastic?.warn?'hold':'yes',fmt=v=>v.toFixed(3);
let current=rows.find(r=>state(r)==='yes')||rows[0];
let en=false,title;
const t=(zh,english)=>en?english:zh;
const labels=Array.from(document.querySelectorAll('[data-en]'),n=>[n,n.textContent]);
const reasons={'irregular grid':'网格形状异常','visible rim prediction error':'已知边缘预测峰值超限',
'variable curvature over unsupported span':'跨度与弯曲离散度乘积超限','low CT support':'CT 支撑不足',
'large rotation':'局部旋转过大','unstable displacement':'位移不稳定','CT extent outside input limits':'所需 CT 范围超过输入限制',
'Insufficient CT around curved seed':'初始曲面周围的 CT 采样范围不足','missing sampled CT':'必要的 CT 采样缺失'};
const count=k=>rows.filter(r=>state(r)===k).length;
function localize(){
 document.documentElement.lang=en?'en':'zh-CN';
 el('language').lang=en?'zh-CN':'en';txt('language',t('English','中文'));
 for(const [n,zh] of labels)n.textContent=t(zh,n.dataset.en);
 title=t({yes:'可选候选',hold:'弹性暂缓 · 不可选',no:'已拒绝 · 仅供核查',none:'无法求解 · 仅原网格'},
         {yes:'Eligible',hold:'Elastic hold · unavailable',no:'Rejected · inspection only',none:'Unsolved · original mesh only'});
 const heading=t('自然缺口审阅','Natural gap review');
 document.title='CT Mend · '+heading;
 txt('title',data.subject+' · '+heading);
 const passed=rows.filter(r=>r.accepted).length;
 txt('totals',rows.length+t(' 孔　2.1 原放行 ',' gaps　2.1 passed ')+passed+t('　弹性暂缓 ','　Elastic hold ')+count('hold')+'　'+count('yes')+t(' 可选　',' eligible　')+count('no')+t(' 拒绝　',' rejected　')+count('none')+t(' 无解',' unsolved'));
 el('mode').setAttribute('aria-label',t('筛选','Filter gaps'));
 el('map').alt=t('网格缺口及白色切片定位点','Gap map with slice anchor in white');
 el('args').setAttribute('aria-label',t('grid_review 可用参数','Arguments for grid_review'));
 el('args').placeholder=t('未选择任何孔','No gaps selected');
 select();
}
el('language').onclick=()=>{en=!en;localize()};
txt('source',data.method+' · '+data.volume);
function select(){
 const ids=Array.from(chosen).sort((a,b)=>a-b);
 txt('n',t('已选 ','Selected ')+ids.length+t(' 孔 / ',' / '+rows.length+' gaps · ')+rows.reduce((a,r)=>a+(chosen.has(r.id)?r.nodes:0),0)+t(' 点',' vertices'));
 el('args').value=ids.length?'--take '+ids.join(' '):'';
 el('clear').disabled=!ids.length;
 const mode=el('mode').value,visible=rows.filter(r=>mode==='all'||state(r)===mode||(mode==='chosen'&&chosen.has(r.id)));
 if(!visible.includes(current))current=visible[0];
 el('ids').replaceChildren();txt('quantity',visible.length+t(' 处',' shown'));
 for(const r of visible){
  const b=document.createElement('button');b.textContent=String(r.id).padStart(2,'0');
  b.className=state(r);b.dataset.picked=chosen.has(r.id);b.setAttribute('aria-pressed',r===current);
  b.title=title[state(r)];b.onclick=()=>{current=r;select()};el('ids').append(b);
 }
 el('detail').hidden=!current;
 if(current)draw(current);
}
function draw(r){
 const k=state(r),s=r.risk,v=r.v2,base='images/'+r.id+'-';
 const at=t('网格行列 ','Grid row, column ')+r.at.join(', ')+' · '+r.nodes+t(' 个缺失节点',' missing vertices');
 el('where').className=k;txt('where','#'+r.id+'　'+title[k]+'　'+at);
 el('take').disabled=k!=='yes';
 txt('take',k!=='yes'?t('不可选择','Unavailable'):chosen.has(r.id)?t('移出选择','Remove from selection'):t('加入选择','Add to selection'));
 el('map').src=base+'mask.png';
 el('why').className=k;
 txt('why',r.accepted?t('通过几何与 CT 支撑检查，边缘预测峰值 < 10，跨度与弯曲离散度乘积 < 20。','Passed geometry and CT checks. Peak rim error < 10 voxels. Span × curvature dispersion < 20.'):
   (r.unsupported?[r.unsupported]:s.reject).map(x=>en?x:reasons[x]||x).join(' · '));
 if(r.elastic?.warn){
  const peak=Number.isFinite(r.elastic.peak)?t('峰值差 '+fmt(r.elastic.peak)+' 体素。','Peak difference '+fmt(r.elastic.peak)+' voxels. '):'';
  el('why').append(t('　弹性参照不一致或未收敛。','　The elastic reference disagrees or failed to converge. ')+peak+
    t('请核对邻层，此孔禁止加入选择。','Inspect adjacent slices. Selection is disabled for this gap.'));
 }
 txt('stats',s?t('边缘峰值 ','Peak rim error ')+fmt(s.rim_peak)+t(' 体素　跨度 × 弯曲离散度 ',' voxels　Span × curvature dispersion ')+fmt(s.reach*s.bend_sd)+t('　风险分 ','　Risk score ')+fmt(s.score)+t('　CT 支撑 ','　CT support ')+fmt(v.support)+t('　最大位移 ','　Max displacement ')+fmt(v.max_move)+t(' 体素',' voxels'):
   t('无数值候选。','No proposal. ')+(r.missing.length?t('求解缺失 CT 块 '+r.missing.length+' 个。',r.missing.length+' required CT chunks missing. '):'')+(r.known.some(Boolean)?t('仅供查看已有数据。','Available data shown for inspection.'):t('三个视窗均无可用 CT。','No CT data available in any view.')));
 const box=el('views');box.replaceChildren();
 ['XY','XZ','YZ'].forEach((key,i)=>{
  const f=document.createElement('figure'),label=document.createElement('figcaption');
  label.textContent=key+' · '+'ZYX'[i]+' = '+r.center[2-i];
  const hint=document.createElement('small'),unknown=(2*r.radius+1)**2-r.known[i];
  hint.textContent=unknown?t('未知 '+unknown+' 像素',unknown+' unknown pixels'):t('视窗完整','Complete view');label.append(hint);
  const b=document.createElement('button');b.className='panel';
  for(const suffix of ['','-lines']){
   const pic=new Image();pic.alt=suffix?t('交线','Mesh intersections'):key+' CT';pic.src=base+key+suffix+'.png';if(suffix)pic.className='trace';b.append(pic);
  }
  b.onclick=()=>{const clone=b.cloneNode(true);clone.onclick=()=>el('zoom').close();el('big').replaceChildren(clone);txt('large','#'+r.id+'　'+label.firstChild.textContent+' · '+hint.textContent);el('zoom').showModal()};
  f.append(label,b);box.append(f);
 });
 txt('loc',t('白点为'+(r.unsupported?'邻近原网格点':'中心附近的补点')+'，行列 '+r.pivot.join(', ')+'。切片中心 XYZ 取整为 '+r.center.join(', ')+'，各轴向外 '+r.radius+' 体素。',
   'The white marker identifies '+(r.unsupported?'a nearby original vertex':'a proposed vertex near the gap center')+' at row, column '+r.pivot.join(', ')+'. Rounded XYZ center ('+r.center.join(', ')+'). Each axis spans ±'+r.radius+' voxels.'));
}
el('mode').onchange=select;el('take').onclick=()=>{if(current&&state(current)==='yes'){const i=current.id;if(chosen.has(i))chosen.delete(i);else chosen.add(i);select()}};
el('clear').onclick=()=>{chosen.clear();select()};el('args').onclick=e=>e.target.select();
const toggle=()=>document.body.classList.toggle('clean',!el('show').checked);
el('show').onchange=toggle;el('hide').onclick=()=>{el('show').checked=!el('show').checked;toggle()};
localize();
</script></html>"""


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("mesh", "volume", "review", "out"):
        cli.add_argument(key, type=Path)
    build(**vars(cli.parse_args()))
