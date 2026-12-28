"""Offline paired inspection of the external TIFXYZ repair study."""

import argparse
import json
import math
from html import escape
from pathlib import Path


def _comparison(rows, method):
    """Use the same paired nodes for both metrics. Missing proposals stay missing."""
    pairs = []
    for row in rows:
        a, b = (row["scores"][key] for key in (method, "guided"))
        if a is None or b is None:
            continue
        if a["n"] != b["n"] or a["n"] <= 0:
            raise ValueError("Expected equal, positive paired node counts")
        pairs.append((a, b))
    nodes = sum(a["n"] for a, _ in pairs)
    result = [f"{len(pairs)} / {len(rows)}", f"{nodes:,}"]
    for field in ("sse", "surface_sse"):
        if not nodes:
            result.extend(("—", "—"))
            continue
        x, y = [
            math.sqrt(math.fsum(p[i][field] for p in pairs) / nodes) for i in (0, 1)
        ]
        lower = sum(b[field] < a[field] for a, b in pairs)
        result.extend((f"{x:.3f} → {y:.3f}", f"{lower} / {len(pairs)}"))
    return result


def _groups(rows):
    def worse(row, key):
        a, b = (row["scores"][k] for k in ("v1", "guided"))
        return a is not None and b is not None and b[key] > a[key]

    groups = [
        ("all", "全部位置", lambda r: True),
        (
            "accepted",
            "V1、V2 共同通过",
            lambda r: r["allow"]["v1"] and r["allow"]["guided"],
        ),
        ("343", "PHerc. 343", lambda r: r["name"] == "PHerc0343"),
        ("172", "PHerc. 172", lambda r: r["name"] == "PHerc0172"),
        ("high", "最高目标组 ≥ 97%", lambda r: r["quantile"] >= 0.97),
        (
            "gapfill",
            "Gapfill、V2 共同通过",
            lambda r: r["allow"]["gapfill"] and r["allow"]["guided"],
        ),
        ("rejected", "V2 拒答", lambda r: not r["allow"]["guided"]),
        ("nodes", "节点误差升高", lambda r: worse(r, "sse")),
        ("surface", "曲面距离升高", lambda r: worse(r, "surface_sse")),
    ]
    pools, table = {}, []
    for key, title, keep in groups:
        indices = [i for i, row in enumerate(rows) if keep(row)]
        method = "gapfill" if key == "gapfill" else "v1"
        cells = _comparison([rows[i] for i in indices], method)
        pools[key] = {"indices": indices, "method": method, "title": title}
        table.append(
            f'<tr data-key="{key}"><th scope="row"><button data-filter="{key}"'
            + ("" if indices else " disabled")
            + ">"
            + escape(title)
            + "</button></th>"
            + "".join(f"<td>{cell}</td>" for cell in cells)
            + "</tr>"
        )
    return pools, "".join(table)


def write_report(batch: Path):
    """Write one new index.html with embedded scores and relative PNG links."""
    batch = Path(batch)
    rows = json.loads((batch / "reports/metrics.json").read_text())["sites"]
    if not rows:
        raise ValueError("Expected at least one external site")
    for row in rows:
        image = row["image"]
        if (
            ":" in image
            or "\\" in image
            or Path(image).is_absolute()
            or ".." in Path(image).parts
            or not (batch / image).is_file()
        ):
            raise ValueError(f"Missing or non-local plate: {image}")
    groups, table = _groups(rows)
    data = json.dumps(
        {"rows": rows, "groups": groups},
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    ).replace("<", r"\u003c")
    html = PAGE.replace("__TABLE__", table).replace("__DATA__", data)
    with (batch / "index.html").open("x", encoding="utf-8") as dst:
        dst.write(html)


PAGE = """<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src 'self' file:; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>Vesuvius Challenge · 跨卷纸面修补</title>
<style>
*{box-sizing:border-box}
body{--ink:#162a2c;--teal:#006e65;--rust:#a63820;--line:#cad1cb;--quiet:#4c605e;
 background:#faf9f5;color:var(--ink);max-width:1360px;width:93%;margin:18px auto;
 font:15px/1.5 system-ui,sans-serif;font-variant-numeric:tabular-nums}
header,footer,.row,nav{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}
header{border-bottom:2px solid var(--ink);padding:0 0 12px}
h1,h2,figure,p{margin:0}
h1{font:clamp(26px,3vw,40px) Georgia,serif;letter-spacing:-.04em}
i,a,.good{color:var(--teal)}
.bad{color:var(--rust)}
a{text-underline-offset:3px}
h2{font-size:18px;letter-spacing:.01em}
header b{font-size:17px}
p,small,footer{color:var(--quiet);font-size:14px}
p{margin-top:7px}
#lead{margin:14px 0;font-size:18px;font-weight:600}
#lead span{white-space:nowrap}
table{border-collapse:collapse;width:100%;text-align:right}
#pools{overflow:auto;margin-top:10px;border-top:1px solid var(--line)}
th,td{padding:5px 12px;white-space:nowrap;border-bottom:1px solid var(--line)}
th:first-child,td:first-child{text-align:left;padding-left:0}
thead th{font-size:13px;color:var(--quiet);font-weight:500}
#pools tr[data-key]{cursor:pointer}
#pools tbody tr:hover{background:#e5ede7}
#pools #summary tr[aria-current=true]{background:#17494a;color:white}
#pools td:nth-child(4),#pools td:nth-child(6){font-weight:600;border-left:1px solid var(--line)}
#pools td{padding-block:3px}
#pools tbody th{padding:0;position:sticky;left:0;background:inherit}
button,select{font:inherit;background:none;color:inherit;cursor:pointer;border:1px solid var(--line);
 padding:6px 10px;border-radius:3px}
#pools button{border:0;text-align:left;width:100%;padding:6px 12px;font-size:14px}
#pools tr{background:#faf9f5}
#pools tr:has(:disabled),button:disabled{cursor:default;color:var(--quiet)}
button:focus-visible,select:focus-visible,a:focus-visible{outline:2px solid #bd642d;outline-offset:-2px}
button:hover:not(:disabled){text-decoration:underline;text-underline-offset:3px}
#caveat{margin:9px 0 18px}
main{display:grid;grid-template-columns:minmax(0,1fr) 336px;gap:30px;border-top:2px solid var(--ink);padding:14px 0}
nav{justify-content:flex-start;gap:5px}
#full{padding:8px 14px;background:var(--ink);color:white;text-decoration:none;font-size:14px;border-radius:3px}
#full:hover{background:var(--teal)}
#plate{width:100%;display:block;cursor:zoom-in;margin:8px 0}
#markers{display:flex;gap:3px;flex-wrap:wrap;margin:10px 0}
#markers button{font-size:13px;min-width:29px;padding:6px 4px}
#markers button.bad{border-color:var(--rust)}
#markers button[aria-current=true]{background:var(--ink);color:white}
#markers button.bad[aria-current=true]{background:var(--rust)}
#decision{font-weight:600}
aside th,aside td{padding:6px 2px;font-size:14px}
aside td:first-child{font-size:13px}
aside tr:last-child{font-weight:700}
aside table{margin:10px 0}
#detail{color:var(--ink);font-weight:600}
details{margin:15px 0 0;padding-top:9px;border-top:1px solid var(--line)}
summary{cursor:pointer;font-weight:600}
footer{margin:6px 0;padding:14px 0 24px;font-size:13px;border-top:1px solid var(--line)}
@media(max-width:940px){
 main{grid-template-columns:minmax(0,1fr);gap:10px}
 #pools table{font-size:14px}
 #pools button{padding:6px}
 #pools td,#pools thead th{padding:4px 8px}
 #pools thead th:first-child{position:sticky;left:0;background:#faf9f5}
 #markers button{min-width:34px}
 select{max-width:48vw}
}
@media(max-width:540px){
 body{margin:12px auto}
 header{gap:4px}
 header b{font-size:15px}
 #lead{font-size:16px;margin:10px 0}
 #pools button{white-space:normal;min-width:119px;max-width:122px;font-size:13px}
 #pools thead th:first-child{white-space:normal}
 .row{gap:4px}
 nav{gap:3px}
 nav button,nav select,#full{font-size:14px;padding:7px 5px}
}
</style>
<header><h1>Vesuvius <i>Challenge</i></h1><b>跨卷纸面修补　/　V2 外部审阅</b></header>
<div id="lead"></div>
<div class="row"><h2>配对比较</h2><small>点击行筛选图版　·　基线 → V2　·　单位为体素，数值越低越好</small></div>
<div id="pools" tabindex="0" aria-label="分组比较，窄屏可左右滚动">
<table id="summary">
 <thead><tr><th>筛选位置</th><th>配对 / 所选</th><th>遮挡节点</th><th>节点 RMSE</th><th>降低位置</th><th>双向面距 RMSE</th><th>降低位置</th></tr></thead>
 <tbody>__TABLE__</tbody>
</table></div>
<p id="caveat">仅 Gapfill 行以 Gapfill 为基线，其他行均对比 V1。除“共同通过”外，统计包含被拒绝的数值候选。无数值时跳过配对，保留图版。各行可重叠。最高组按目标分位筛选。</p>
<main>
 <figure>
  <div class="row" id="bar">
   <nav><button id="prev" aria-label="上一处">←</button>
    <select id="picker" aria-label="选择审阅位置"></select>
    <button id="next" aria-label="下一处">→</button></nav>
   <a href="#" id="full" target="_blank" rel="noopener">查看原图 ↗</a>
  </div>
  <a id="open" target="_blank" rel="noopener"><img id="plate" alt=""></a>
  <p id="caption"></p>
 </figure>
 <aside>
  <h2 id="where"></h2><p id="meta"></p>
  <div id="markers"></div>
  <p id="key">红框标出 V2 拒答或至少一项误差高于当前基线的位置。</p>
  <div aria-live="polite"><p id="decision"></p><p id="detail"></p></div>
  <table>
   <thead><tr><th>方法</th><th>节点</th><th>面距</th><th>峰值</th><th>&gt;4</th></tr></thead>
   <tbody id="scores"></tbody>
  </table>
  <p>节点与面距列为 RMSE，峰值和末列分别为最大节点误差与误差超过 4 体素的节点数。* 表示未通过，横线表示无数值。</p>
  <details open><summary>两种误差如何解读</summary>
   <p>节点误差比较同一网格索引的三维坐标。沿曲面移动位置也会产生节点误差。</p>
   <p>面距取遮挡节点到另一完整网格最近三角形的距离，两个方向的平方误差各占一半。汇总先合并平方误差，再按节点数计算均方根，不按面积加权。</p>
   <p>这里评估的是人为遮挡的已发布网格。即使距离很小或通过筛查，也无法单凭本页确认纸层身份。</p>
  </details>
 </aside>
</main>
<footer><span>Vesuvius Challenge · CT Scans of Herculaneum Papyri · CC BY-NC 4.0</span><a href="reports/metrics.json">原始指标 JSON</a></footer>
<script>
const {rows,groups}=__DATA__;
const el=id=>document.getElementById(id), fmt=n=>n.toFixed(3), code=i=>String(i).padStart(2,'0');
const methods={v1:'V1',vc:'VC3D',gapfill:'Gapfill',koiter_scaled:'Koiter scaled',seed:'V2 初值',guided:'V2'};
const kinds={square:'方形',disc:'圆形',tear:'撕裂形'};
const reasons={'irregular grid':'网格不规则','low CT support':'CT 证据不足','unstable displacement':'位移不稳定','large rotation':'转角过大'};
let current=0, active;
const label=i=>code(i)+' · PHerc. '+Number(rows[i].name.slice(5))+' · '+(kinds[rows[i].kind]||rows[i].kind);
const worse=(r,base)=>r.scores.guided && r.scores[base] &&
 ['sse','surface_sse'].some(k=>r.scores.guided[k]>r.scores[base][k]);
function show(i){
 current=i;
 const r=rows[i], a=r.scores[active.method], b=r.scores.guided, ok=r.allow.guided;
 el('picker').value=i;
 for(const btn of el('markers').children) btn.setAttribute('aria-current',Number(btn.dataset.id)===i);
 el('plate').alt=label(i)+' 对照图';
 el('plate').src=el('full').href=el('open').href=r.image;
 el('caption').textContent='从左到右为遮挡前的网格、V1、'+(r.scores.gapfill?'Gapfill':'VC3D（Gapfill 无解）')+'、V2。图中包含供复核的候选，是否通过以表格为准。';
 el('where').textContent=active.title+'　'+(active.indices.indexOf(i)+1)+' / '+active.indices.length;
 const actual=r.eligible>1?(100*r.rank/(r.eligible-1)).toFixed(2)+'%':'—';
 el('meta').textContent='网格 (y, x) = ('+r.y+', '+r.x+') · 半径 '+r.radius+' · 目标 '+(100*r.quantile).toFixed(1)+'% · 实际 '+actual;
 el('decision').className=ok?'good':'bad';
 el('decision').textContent=ok?'V2 通过检查，仍需人工核对。':'V2 拒答 · '+r.guided.reject.map(x=>reasons[x]||x).join('、');
 const delta=x=>(x>0?'+':'')+fmt(x);
 el('detail').textContent=a&&b?'相对 '+methods[active.method]+' 的变化（体素）　节点 '+delta(b.rmse-a.rmse)+'，面距 '+delta(b.surface_rmse-a.surface_rmse)+'。':'该位置缺少可配对的数值。';
 el('scores').replaceChildren();
 for(const [name,title] of Object.entries(methods)){
  const s=r.scores[name], row=el('scores').insertRow();
  const values=s?[fmt(s.rmse),fmt(s.surface_rmse),s.peak.toFixed(2),s.outliers]:['—','—','—','—'];
  if(!r.allow[name])row.className='bad';
  for(const v of [title+(r.allow[name]?'':' *'),...values]) row.insertCell().textContent=v;
 }
}
function choose(key){
 active=groups[key];
 for(const row of document.querySelectorAll('[data-key]')){
  const on=row.dataset.key===key;
  row.setAttribute('aria-current',on);
  row.querySelector('button').setAttribute('aria-pressed',on);
 }
 el('picker').replaceChildren();
 el('markers').replaceChildren();
 for(const i of active.indices){
  el('picker').add(new Option(label(i),i));
  const btn=document.createElement('button');
  btn.dataset.id=i;
  btn.textContent=code(i);
  btn.title=label(i);
  if(!rows[i].allow.guided||worse(rows[i],active.method)) btn.className='bad';
  btn.onclick=()=>show(i);
  el('markers').append(btn);
 }
 el('next').disabled=el('prev').disabled=active.indices.length<2;
 show(active.indices.includes(current)?current:active.indices[0]);
}
const count=groups.rejected.indices.length;
el('lead').textContent=rows.length+' 处模拟缺口，V2 通过 '+(rows.length-count)+' 处，拒答 '+count+' 处。与 V1 相比，'+groups.nodes.indices.length+' 处节点误差升高，'+groups.surface.indices.length+' 处面距升高。';
for(const row of document.querySelectorAll('[data-key]')){
 const key=row.dataset.key;
 if(groups[key].indices.length) row.onclick=()=>choose(key);
}
function step(d){
 const ids=active.indices;
 show(ids[(ids.indexOf(current)+d+ids.length)%ids.length]);
}
el('picker').onchange=e=>show(Number(e.target.value));
el('prev').onclick=()=>step(-1);
el('next').onclick=()=>step(1);
document.addEventListener('keydown',e=>{
 if(e.target.tagName==='SELECT'||e.target.id==='pools'||e.ctrlKey||e.altKey||e.metaKey)return;
 if(['ArrowLeft','ArrowRight'].includes(e.key)){e.preventDefault();step(e.key==='ArrowLeft'?-1:1)}
});
choose('all');
</script>
</html>
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    write_report(parser.parse_args().batch)
