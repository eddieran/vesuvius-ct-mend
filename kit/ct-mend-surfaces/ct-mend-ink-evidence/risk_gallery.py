"""Generate a portable offline review of paired repairs and export decisions."""

import argparse
import json
from pathlib import Path
from urllib.parse import quote


def write_gallery(batch, rows, unsupported=()):
    """Keep all scored proposals visible, including those rejected for export."""
    batch = Path(batch).resolve()
    sites = []
    for row in rows:
        image = Path(row["image"])
        if (
            image.is_absolute()
            or not (batch / image).resolve().is_relative_to(batch)
            or image.suffix.lower() != ".png"
            or not (batch / image).is_file()
        ):
            raise ValueError(f"Expected a local comparison PNG: {image}")
        a, b = row["scores"]["guided"], row["scores"]["guarded"]
        if a["n"] != b["n"] or a["n"] <= 0:
            raise ValueError("Expected the same positive number of paired nodes")
        sites.append({**row, "image": quote(image.as_posix())})
    if not sites:
        raise ValueError("No paired sites")
    payload = {"rows": sites, "unsupported": list(unsupported)}
    data = json.dumps(
        payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    html = PAGE.replace("__SITES__", data.replace("<", r"\u003c"))
    with (batch / "index.html").open("x", encoding="utf-8") as dst:
        dst.write(html)


PAGE = """<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src 'self' file:; script-src 'unsafe-inline'; style-src 'unsafe-inline'">
<title>Vesuvius Challenge · 纸面修补风险复核</title>
<style>
*{box-sizing:border-box}
body{--ink:#142d30;--teal:#006d60;--rust:#ac381d;--text:#48605f;--rule:#c6d0cb;
 margin:18px auto;width:min(93%,1370px);background:#faf9f5;color:var(--ink);
 font:15px/1.55 system-ui,sans-serif;font-variant-numeric:tabular-nums}
h1,h2,h3,p,figure{margin:0}
h1{font:clamp(27px,3vw,40px) Georgia,serif;letter-spacing:-.045em}
h2{font-size:18px}
h3{font-size:16px}
i,.good,a{color:var(--teal)}
.bad{color:var(--rust)}
a{text-underline-offset:3px}
header,footer,nav,.row{display:flex;align-items:center;justify-content:space-between;gap:9px;flex-wrap:wrap}
header{padding-bottom:12px;border-bottom:2px solid var(--ink)}
header b{font-size:17px}
p,footer,small,figcaption{font-size:14px;color:var(--text)}
p{margin-top:7px}
#lead{margin:14px 0;color:var(--ink);font-size:18px;font-weight:550}
#lead b{color:var(--rust)}
#unsupported{color:var(--rust);font-size:14px;overflow-wrap:anywhere;margin-bottom:12px}
button,select{font:inherit;font-size:14px;color:inherit;background:transparent;border:1px solid var(--rule);
 padding:7px 11px;border-radius:3px;cursor:pointer}
button:hover:not(:disabled){text-decoration:underline;text-underline-offset:4px}
button:disabled{opacity:.6;cursor:default}
button:focus-visible,select:focus-visible,a:focus-visible{outline:2px solid #bc6032;outline-offset:-2px}
table{border-collapse:collapse;width:100%;text-align:right;font-size:14px}
td,th{padding:6px 8px;white-space:nowrap;border-bottom:1px solid var(--rule)}
td:first-child,th:first-child{text-align:left;padding-left:0}
th{font-size:13px;color:var(--text);font-weight:500}
#groups{margin-top:9px;border-top:1px solid var(--rule)}
#groups tbody td:nth-child(4),#groups tbody td:nth-child(5){font-weight:600}
#groups tbody td:first-child{padding:0}
#groups button{width:100%;text-align:left;border:0;padding:7px 11px}
#groups tr[data-key]:not(.empty){cursor:pointer}
#groups tr[data-key]:hover:not(.empty){background:#e1ede8}
#groups tr[aria-current=true],#groups tr[aria-current=true]:hover:not(.empty){background:#184a49;color:white}
main{display:grid;grid-template-columns:minmax(0,1fr) 344px;gap:30px;margin:18px 0;
 padding-top:14px;border-top:2px solid var(--ink)}
nav{gap:5px}
#full{padding:8px 14px;background:var(--ink);color:white;text-decoration:none;font-size:14px;border-radius:3px}
#full:hover{background:var(--teal)}
#plate{display:block;width:100%;margin:10px 0;cursor:zoom-in}
#markers{display:flex;gap:3px;flex-wrap:wrap;margin:12px 0 7px}
#markers button{font-size:13px;min-width:30px;padding:6px 3px}
#markers button[data-state=reject]{border-style:dashed;border-color:var(--rust)}
#markers button[data-state=miss]{color:var(--rust);border:2px solid var(--rust)}
#markers button[aria-current=true]{background:var(--ink);color:white}
#markers button[data-state=miss][aria-current=true]{background:var(--rust);color:white}
#decision{border-top:1px solid var(--rule);margin-top:16px;padding-top:10px;font-weight:650;font-size:17px}
#reason{overflow-wrap:anywhere}
aside td,aside th{font-size:13px;padding:6px 2px}
#scores tr:last-child{font-weight:650}
#detail{margin-top:12px;color:var(--ink);font-weight:550}
details{margin-top:14px;border-top:1px solid var(--rule);padding-top:10px}
summary{cursor:pointer;font-weight:550}
footer{font-size:13px;padding:13px 0 24px;border-top:1px solid var(--rule)}
@media(max-width:980px){
 main{grid-template-columns:minmax(0,1fr);gap:12px}
 td,th{padding:5px 4px}
 #groups td,#groups th,#groups button{font-size:13px}
 #groups button{padding:7px}
 #markers button{min-width:35px}
}
@media(max-width:760px){
 body{margin:12px auto}
 header b{font-size:15px}
 #lead{font-size:16px;margin:10px 0}
 #groups,#groups tbody{display:block}
 #groups thead{display:none}
 #groups tbody tr{display:grid;grid-template-columns:1fr 1fr;padding:6px 7px;border-bottom:1px solid var(--rule);gap:3px 9px}
 #groups tbody td{border:0;white-space:normal;text-align:left;padding:0;font-size:12px}
 #groups tbody td:first-child{grid-column:1/-1}
 #groups button{padding:3px 0;font-size:14px;font-weight:600}
 #groups tbody td:not(:first-child)::before{content:attr(data-label) ' ';font-weight:400}
 #groups tbody td:nth-child(4),#groups tbody td:nth-child(5){grid-column:1/-1;font-size:13px}
 #groups tbody tr:not([aria-current=true]){grid-template-columns:1fr auto;align-items:center;padding-block:3px}
 #groups tbody tr:not([aria-current=true]) td:first-child{grid-column:1}
 #groups tbody tr:not([aria-current=true]) td:nth-child(n+3){display:none}
 nav,.row{gap:4px}
 select{max-width:49vw}
 nav button,select,#full{padding:8px 6px}
}
</style>
<header><h1>Vesuvius <i>Challenge</i></h1><b>纸面修补　/　导出风险复核</b></header>
<p id="lead"></p>
<div id="unsupported" hidden></div>
<div class="row"><h2>同位比较</h2><small>点选分组查看原图　·　V2 → 新候选　·　误差单位为体素，越低越好</small></div>
<table id="groups">
 <thead><tr><th>分组</th><th>位置数</th><th>节点数</th><th>节点 RMSE</th><th>双向面距 RMSE</th><th>准许导出</th><th>漏检</th></tr></thead>
 <tbody></tbody>
</table>
<p>各行可重叠。按相同位置合并平方误差，再按节点数计算均方根。被拒绝的候选也计入误差。漏检指已准许导出，且至少一个节点的误差严格大于 10 体素。</p>
<main>
 <figure>
  <div class="row">
   <nav><button id="prev" aria-label="上一处">←</button><select id="picker" aria-label="选择位置"></select><button id="next" aria-label="下一处">→</button></nav>
   <a id="full" target="_blank" rel="noopener">查看原图 ↗</a>
  </div>
  <a id="open" target="_blank" rel="noopener"><img id="plate" alt=""></a>
  <figcaption>图中保留拒答候选，便于逐处复核。用左右方向键切换位置。</figcaption>
 </figure>
 <aside>
  <h2 id="where"></h2>
  <p id="coords"></p>
  <div id="markers"></div>
  <small>按新候选标记，虚线框为拒答，红色粗框为漏检。</small>
  <div aria-live="polite"><div id="decision"></div><p id="reason"></p></div>
  <p id="detail"></p>
  <table>
   <thead><tr><th>方法</th><th>节点</th><th>面距</th><th>峰值</th><th>复核</th></tr></thead>
   <tbody id="scores"></tbody>
  </table>
  <details open><summary>风险分与误差</summary>
   <p>风险分越低越好。达到 1 即拒答，低于 1 仍可能被其他规则拦截。实际决定以导出记录为准。峰值由遮挡前的坐标核对得到，仅供事后评测。</p>
   <p>节点误差比较同一索引的三维坐标。面距取遮挡节点至另一网格最近三角面的距离，两个方向的平方误差各占一半。两列均为 RMSE。</p>
   <p>本页核查人为遮挡的网格。通过检查仍需人工确认纸层身份。</p>
  </details>
 </aside>
</main>
<footer><span>Vesuvius Challenge · CT Scans of Herculaneum Papyri · CC BY-NC 4.0</span><a href="reports/metrics.json">原始指标 JSON</a></footer>
<script>
const {rows,unsupported}=__SITES__;
const el=id=>document.getElementById(id);
const fmt=n=>n.toFixed(3);
const threshold=(n,t)=>n!==t&&Number(fmt(n))===t?String(n):fmt(n);
const original=i=>rows[i].index??i;
const code=i=>String(i).padStart(2,'0');
const state=(r,k)=>!r.allow[k]?'reject':r.scores[k].peak>10?'miss':'allow';
const statusText={reject:'拒答',miss:'漏检',allow:'通过'};
const label=i=>code(original(i))+' · '+rows[i].name+' · '+rows[i].kind;
const groups=new Map();
function add(key,title,filter){
 const ids=rows.map((_,i)=>i).filter(i=>filter(rows[i]));
 const pool=ids.map(i=>rows[i]);
 groups.set(key,{title,ids});
 const tr=el('groups').tBodies[0].insertRow();
 tr.dataset.key=key;
 const button=document.createElement('button');
 button.textContent=title;
 button.dataset.filter=key;
 tr.insertCell().append(button);
 const sum=f=>pool.reduce((a,r)=>a+f(r),0);
 const n=sum(r=>r.scores.guarded.n);
 const pair=f=>['guided','guarded'].map(f).join(' → ');
 const rms=field=>n?pair(k=>fmt(Math.sqrt(sum(r=>r.scores[k][field])/n))):'—';
 const values=[ids.length,n,rms('sse'),rms('surface_sse'),
   pair(k=>sum(r=>Number(r.allow[k]))),pair(k=>sum(r=>Number(state(r,k)==='miss')))];
 values.forEach((value,i)=>{
  const cell=tr.insertCell();
  cell.dataset.label=el('groups').tHead.rows[0].cells[i+1].textContent;
  cell.textContent=value;
 });
 if(ids.length) tr.onclick=()=>choose(key);
 else {button.disabled=true;tr.className='empty'}
}
let active,current=0;
function show(i){
 current=i;
 const r=rows[i], a=r.scores.guided, b=r.scores.guarded, decision=state(r,'guarded');
 el('picker').value=original(i);
 for(const btn of el('markers').children) btn.setAttribute('aria-current',Number(btn.dataset.id)===original(i));
 el('plate').alt=label(i)+' 纸面修补对照';
 el('plate').src=el('full').href=el('open').href=r.image;
 el('where').textContent=active.title+'　'+(active.ids.indexOf(i)+1)+' / '+active.ids.length;
 el('coords').textContent='网格 (y, x) = ('+r.y+', '+r.x+') · 半径 '+r.radius+' · '+b.n+' 个节点';
 el('decision').className=decision==='allow'?'good':'bad';
 el('decision').dataset.state=decision;
 el('decision').textContent='新候选'+statusText[decision]+'　风险分 '+threshold(r.risk.score,1);
 const why=r.risk.reject.join('、')||(r.risk.score>=1?'风险分达到拒答阈值':'其他导出规则');
 el('reason').textContent=decision==='reject'?'拒绝导出。'+why+'。保留候选供复核。':
  (decision==='miss'?'已准许导出，峰值 '+threshold(b.peak,10)+' 体素超过限值。':'准许导出，峰值未超过 10 体素。');
 const delta=x=>(x>0?'+':'')+fmt(x);
 el('detail').textContent='相对 V2 的变化　节点 '+delta(b.rmse-a.rmse)+'，面距 '+delta(b.surface_rmse-a.surface_rmse);
 el('scores').replaceChildren();
 for(const [k,title] of [['v1','V1'],['guided','V2'],['guarded','新候选']]){
  const s=r.scores[k], row=el('scores').insertRow(), tag=state(r,k);
  for(const value of [title,fmt(s.rmse),fmt(s.surface_rmse),threshold(s.peak,10),statusText[tag]]) row.insertCell().textContent=value;
  row.lastChild.className=tag==='allow'?'good':'bad';
 }
}
function choose(key){
 active=groups.get(key);
 for(const tr of el('groups').tBodies[0].rows){
  const on=tr.dataset.key===key;
  tr.setAttribute('aria-current',on);
  tr.querySelector('button').setAttribute('aria-pressed',on);
 }
 el('markers').replaceChildren();
 el('picker').replaceChildren();
 for(const i of active.ids){
  el('picker').add(new Option(label(i),original(i)));
  const b=document.createElement('button');
  b.dataset.id=original(i);
  b.dataset.state=state(rows[i],'guarded');
  b.textContent=code(original(i));
  b.title=label(i)+' · '+statusText[b.dataset.state];
  b.onclick=()=>show(i);
  el('markers').append(b);
 }
 el('prev').disabled=el('next').disabled=active.ids.length===1;
 show(active.ids.includes(current)?current:active.ids[0]);
}
function step(delta){
 const ids=active.ids;
 show(ids[(ids.indexOf(current)+delta+ids.length)%ids.length]);
}
add('all','全部位置',()=>true);
for(const name of [...new Set(rows.map(r=>r.name))].sort()) add(name,name,r=>r.name===name);
add('both','两者共同通过',r=>r.allow.guided&&r.allow.guarded);
add('rejected','新候选拒答',r=>!r.allow.guarded);
add('missed','新候选漏检',r=>state(r,'guarded')==='miss');
add('v2missed','V2 漏检',r=>state(r,'guided')==='miss');
const refused=groups.get('rejected').ids.length;
el('lead').textContent='预选 '+(rows.length+unsupported.length)+' 处，可计算 '+rows.length+' 处。新候选准许导出 '+(rows.length-refused)+' 处，拒答 '+refused+' 处。';
if(unsupported.length){
 el('unsupported').hidden=false;
 el('unsupported').textContent=unsupported.length+' 处不满足输入要求，不计入拒答、漏检或误差汇总。';
 for(const r of unsupported){
  const line=document.createElement('div');
  line.textContent=code(r.index)+' · '+r.name+'　'+r.reason;
  el('unsupported').append(line);
 }
}
const alert=document.createElement('b');
alert.textContent='漏检位置数　V2 '+groups.get('v2missed').ids.length+' → 新候选 '+groups.get('missed').ids.length;
el('lead').append(alert);
el('picker').onchange=e=>show(active.ids[e.target.selectedIndex]);
el('prev').onclick=()=>step(-1);
el('next').onclick=()=>step(1);
document.addEventListener('keydown',e=>{
 if(e.target.tagName==='SELECT'||e.ctrlKey||e.altKey||e.metaKey)return;
 if(['ArrowLeft','ArrowRight'].includes(e.key)){e.preventDefault();step(e.key==='ArrowLeft'?-1:1)}
});
choose('all');
</script>
</html>
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    batch = parser.parse_args().batch
    report = json.loads((batch / "reports" / "metrics.json").read_text())
    write_gallery(batch, report["sites"], report.get("unsupported", ()))
