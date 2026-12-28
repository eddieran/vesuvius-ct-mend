"""Build an offline PHerc. 139 gallery from sealed score maps and aggregate reports."""

import argparse
import base64
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from ink_bridge_score import CONTROL, METHODS, checked_scores, pixel_tags

ROOT = Path(__file__).resolve().parent
HISTORICAL = ROOT / "outputs/ink-bridge-139"
T2 = ROOT / "outputs/ink-bridge-t2"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def png(a):
    data = io.BytesIO()
    Image.fromarray(a).save(data, format="PNG")
    return "data:image/png;base64," + base64.b64encode(data.getvalue()).decode()


def region(record, use, scores, t2):
    """Use unrounded maps to check the published comparison and split flips by sign."""
    ink = record["ink"]
    if int(use.sum()) != ink["pixels"] or (ink["supervised"] is None) != t2:
        raise ValueError("Incompatible pixel counts or supervision")
    result = dict(pixels=ink["pixels"], supervised=ink["supervised"], methods={})
    values = {k: a[use] for k, a in scores.items()}
    for k, v in values.items():
        item = ink["methods"][k]
        counts = item["supervision"]
        if t2:
            if counts is not None:
                raise ValueError("T2 must be label free")
        elif sum(counts[j] for j in ("tp", "tn", "fp", "fn")) != ink["supervised"]:
            raise ValueError("Incorrect supervised denominator")
        method = dict(supervision=counts, geometry=record.get("geometry", {}).get(k))
        for ref in CONTROL:
            b = values[ref]
            up = int(np.count_nonzero((v >= .5) & (b < .5)))
            down = int(np.count_nonzero((v < .5) & (b >= .5)))
            expected = item["vs_" + ref]
            if up + down != expected["flips"] or (v.size and not math.isclose(
                    float(np.mean(abs(v-b), dtype=float)), expected["mae"], abs_tol=1e-9)):
                raise ValueError(f"Score map disagrees with {k} vs {ref}")
            method[ref] = dict(**expected, up=up, down=down)
        result["methods"][k] = method
    return result


def dataset(batch, t2, title):
    batch = Path(batch)
    metrics = batch / "reports/metrics.json"
    report = json.loads(metrics.read_text())
    if report["revision"] != (2 if t2 else 1) or report["control"]["t2"] is not t2:
        raise ValueError(f"Unexpected registration in {batch}")
    tags = pixel_tags(t2)
    sites = report["sites"]
    if sorted(r["index"] for r in sites) != list(range(9)) or set(np.unique(tags)) != set(range(10)):
        raise ValueError("Expected the 3 × 3 mask panel")
    images, scores = {"tags": png(tags)}, {}
    hashes = {"reports/metrics.json": digest(metrics)}
    audit = batch / "reports/centering.json"
    if t2 and audit.is_file():
        if json.loads(audit.read_text())["centered"] != report["control"]:
            raise ValueError("Centering audit disagrees with control")
        hashes["reports/centering.json"] = digest(audit)
        title = "T2 校准后"
    for method in (*METHODS, *CONTROL):
        folder = "predictions" if method in METHODS else "control"
        path = batch / folder / f"{method}-scores.npy"
        hashes[path.relative_to(batch).as_posix()] = digest(path)
        a = scores[method] = checked_scores(path)
        # 0.5 maps exactly to code 128. Quantization is only for display.
        quantized = np.minimum(a*256, 255).astype("u1")
        if not np.array_equal(quantized >= 128, a >= .5):
            raise ValueError("Display threshold changed")
        images[method] = png(quantized)
    scopes = {}
    for key in ("common", "all"):
        record = report["subsets"][key]
        ids = [r["index"] for r in sites if key == "all" or
               all(r["allow"][k] for k in ("mend", "vc", "gapfill"))]
        if ids != record["indices"]:
            raise ValueError("Unexpected comparison set")
        use = np.isin(tags, np.array(ids, dtype=int) + 1)
        scopes[key] = dict(indices=ids, **region(record, use, scores, t2))
    scopes["full"] = region(dict(ink=report["full_roi"]), tags >= 0, scores, t2)
    for r in sites:
        idx = r["index"]
        mask = tags == idx + 1
        y, x = np.nonzero(mask)
        top, left = int(y.min()), int(x.min())
        h, w = int(y.max()+1)-top, int(x.max()+1)-left
        side = max(h, w) + 48
        crop = [max(0, min(1024-side, left + (w-side)//2)),
                max(0, min(1024-side, top + (h-side)//2)), side]
        scopes[str(idx)] = dict(**region(r, mask, scores, t2), crop=crop, indices=[idx],
                                **{k: r[k] for k in ("shape", "y", "x", "nodes", "allow")})
    return dict(title=title, source=batch.name, t2=t2, hashes=hashes, scopes=scopes,
                changed=report["control"].get("changed")), images


def write_gallery(out, historical=HISTORICAL, t2=T2, extra_t2=None):
    out = Path(out)
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    sources = [(historical, False, "历史版"), (t2, True, "T2 初始")]
    if extra_t2:
        sources.append((extra_t2, True, "T2 补充"))
    sets, images = zip(*(dataset(*args) for args in sources))
    summary = json.dumps(sets, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    page = PAGE.replace("__MAPS__", json.dumps(images)).replace("__SETS__", summary.replace("<", r"\u003c"))
    out.mkdir(parents=True)
    (out / "reports").mkdir()
    (out / "reports/summary.json").write_text(summary + "\n", encoding="utf-8")
    (out / "index.html").write_text(page, encoding="utf-8")
    lock = out / "manifest.sha256"
    lock.write_text("".join(f"{digest(out / name)}  {name}\n" for name in ("index.html", "reports/summary.json")))
    print(out / "index.html", "manifest", digest(lock))


PAGE = """<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>墨迹响应对照 · PHerc. 139</title>
<style>
*{box-sizing:border-box}
body{--ink:#172f32;--moss:#08655c;--warm:#a23820;--line:#cbd2c9;--muted:#526463;
 width:min(94%,1340px);margin:18px auto;background:#f8f7f1;color:var(--ink);
 font:15px/1.55 system-ui,sans-serif;font-variant-numeric:tabular-nums}
header,footer,nav,.flex,#holes,#versions{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
header,footer,nav,.flex{justify-content:space-between}
header{padding-bottom:12px;border-bottom:2px solid var(--ink)}
h1,h2,p,figure{margin:0}
h1{font:normal clamp(26px,3vw,40px)/1.25 Georgia,serif}
h2{font-size:18px}
a,b{color:var(--moss)}a{text-underline-offset:3px}
small,p,footer{color:var(--muted);font-size:14px}
p{margin:6px 0}
#limits{color:var(--warm);font-weight:600}
#source{overflow-wrap:anywhere}
button,select{font:inherit;font-size:14px;border:1px solid #a9b9b4;background:#fffefa;color:var(--ink);
 border-radius:3px;padding:7px 12px;cursor:pointer}
button[aria-pressed=true],button:hover,select:hover{background:var(--ink);color:white}
button:focus-visible,select:focus-visible,a:focus-visible{outline:2px solid var(--warm);outline-offset:2px}
label{font-size:13px;color:var(--muted)}
select{margin-left:8px}
nav{margin:14px 0 8px}
#holes{gap:4px}
#holes button{padding:6px 9px}
#status{padding:6px 0}
#plates{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}
figcaption{display:flex;align-items:center;justify-content:space-between;gap:6px;margin-bottom:6px;flex-wrap:wrap;font-size:15px;font-weight:650}
figcaption small{font-size:13px;font-weight:400}
canvas{display:block;width:100%;height:auto;background:#102433;cursor:zoom-in}
canvas[data-zoom=true]{cursor:zoom-out;image-rendering:pixelated}
#legend{margin:9px 0 14px;font-size:13px;color:var(--muted)}
#legend span{display:inline-flex;align-items:center;gap:6px}
#scale{display:inline-block;width:128px;height:10px;background:linear-gradient(90deg,#101e35,#176276,#39aa9c,#edd771,#fff4ca)}
.dot{width:12px;height:12px;border-radius:1px;display:inline-block;background:#ea632d}
.dot.blue{background:#12adcf}
section{border-top:1px solid var(--ink);padding:12px 0}
table{border-collapse:collapse;width:100%;font-size:14px;text-align:right;white-space:nowrap}
th,td{border-bottom:1px solid var(--line);padding:6px}
th{font-weight:500;color:var(--muted);font-size:13px}
td:first-child,th:first-child{text-align:left;padding-left:0}
td:last-child,th:last-child{padding-right:0}
td button{font-size:14px;padding:4px 8px}
tr[data-active=true]{background:#e1eee7}
footer{border-top:2px solid var(--ink);padding:12px 0 24px}
[hidden]{display:none!important}
@media(max-width:920px){
 #plates{gap:6px}
 nav{justify-content:flex-start}
 #holes{width:100%}
 #holes button{padding:7px 9px}
 th,td{padding:6px 2px;font-size:12px}
}
@media(max-width:760px){
 body{margin:10px auto}
 header{padding-bottom:6px}
 nav{display:grid;grid-template-columns:1fr 1fr;align-items:end;margin-top:10px}
 label:first-child,#holes{grid-column:1/-1}
 label{min-width:0}
 select{margin:0;display:block;width:100%;padding:7px 4px}
 #holes{display:grid;grid-template-columns:repeat(9,1fr)}
 #holes button{padding:7px 0}
 #plates{grid-template-columns:1fr 1fr}
 #plates figure:last-child{grid-column:1/-1}
 #plates figure:last-child canvas{width:min(100%,380px);margin:auto}
 figcaption{font-size:14px;gap:3px}
 #legend{justify-content:flex-start}
 table,tbody{display:block}
 thead{display:none}
 tr{display:grid;grid-template-columns:repeat(3,1fr);gap:2px 10px;border-bottom:1px solid var(--line);padding:7px 4px}
 td{display:flex;flex-direction:column;text-align:left;border:0;padding:0;font-size:13px}
 td:first-child{grid-column:1/-1;align-items:flex-start}
 td:not(:first-child)::before{content:attr(data-label);font-size:12px;color:var(--muted)}
}
</style>
<header><h1>墨迹响应对照 <i>· PHerc. 139</i></h1><div id="versions" aria-label="配准版本"></div></header>
<p id="limits"></p>
<p>同一卷轴 w035，九处人工遮挡同时修补。各版本共用同一墨迹模型，不能视作独立重复。颜色表示模型响应，无法据此确认文字。</p>
<nav>
<label>比较范围<select id="scope">
<option value="common">三法共同通过的孔芯</option><option value="all">全部九孔孔芯</option><option value="full">完整视野 · 含未遮挡区</option>
</select></label>
<label>比较对象<select id="method"></select></label>
<label>参考响应<select id="ref"><option value="intact">完整网格重渲染</option><option value="archive">官方存档层推理</option></select></label>
<div id="holes" aria-label="放大单孔"></div>
</nav>
<div class="flex" id="status"><h2 id="where"></h2><small id="counts"></small></div>
<div id="plates">
 <figure><figcaption><span id="left"></span><small>参考</small></figcaption><canvas id="reference" width="1024" height="1024"></canvas></figure>
 <figure><figcaption><span id="right"></span><small id="mae"></small></figcaption><canvas id="candidate" width="1024" height="1024"></canvas></figure>
 <figure><figcaption>阈值翻转<small id="flip"></small></figcaption><canvas id="difference" width="1024" height="1024"></canvas></figure>
</div>
<div class="flex" id="legend"><span>响应 0 <i id="scale"></i> 1</span>
 <span><i class="dot"></i>上穿 0.5 <b id="up"></b>　<i class="dot blue"></i>下穿 0.5 <b id="down"></b></span>
 <span id="hint"></span></div>
<section>
 <div class="flex"><h2>同位指标</h2><small id="compare"></small></div>
 <table><thead><tr><th>选择对象</th><th>节点 RMSE</th><th>双向面距 RMS</th><th>响应 MAE</th><th>翻转像素</th><th>翻转占比</th><th>监督 F₀.₅</th></tr></thead><tbody id="scores"></tbody></table>
 <p id="evidence"></p><p id="availability"></p>
 <p>前两项单位为体素。响应 MAE 是相对所选参考的平均绝对差。翻转统计一侧响应 ≥ 0.5 而另一侧低于 0.5 的像素，橙色表示比较对象升至阈值或以上，蓝色表示降到阈值以下。数值来自原始响应，图像用 8 位色阶显示。</p>
 <p>孔芯依据最近的被遮挡网格点划定，白线描出其边界。三法共同通过取 CT Mend、VC3D、Gapfill 的交集。VC3D 仅检查是否填全。方向先验是 CT 修正前的几何估计。两种完整参考均未遮挡。全视野不计算几何误差。</p>
 <p id="control"></p><p id="source"></p>
</section>
<footer><span>维苏威挑战赛 · Giorgio Angelotti 等 · CC BY-NC 4.0</span><a href="reports/summary.json">指标与来源指纹 ↗</a></footer>
<script>
const sets=__SETS__, maps=__MAPS__;
const el=id=>document.getElementById(id), txt=(id,v)=>el(id).textContent=v;
const names={mend:'CT Mend 2.1',vc:'VC3D',gapfill:'Gapfill',prior:'方向先验',intact:'完整网格重渲染',archive:'官方存档层推理'};
const fmt=(v,n=4)=>v==null?'—':v.toFixed(n), num=n=>n.toLocaleString('en-US'), pct=(n,d)=>d?(100*n/d).toFixed(2)+'%':'—';
const code=i=>String(i).padStart(2,'0'), option=(id,k,title)=>el(id).add(new Option(title,k));
const button=(id,label,fn)=>{const b=document.createElement('button');b.textContent=label;b.onclick=fn;el(id).append(b);return b};
let version=0,revision=0,cache=new Map();
sets.forEach((d,i)=>button('versions',d.title,()=>{version=i;render()}).dataset.version=i);
for(const [k,name] of Object.entries(names))option('method',k,name);
for(let i=0;i<9;i++){
 option('scope',i,'单孔 '+code(i));
 button('holes',code(i),()=>{el('scope').value=i;render()}).dataset.id=i;
}
for(const id of ['scope','method','ref'])el(id).onchange=render;
const W=1024;
function decode(v,key){
 const id=v+'-'+key;
 if(!cache.has(id))cache.set(id,(async()=>{
  const img=new Image();img.src=maps[v][key];await img.decode();
  const c=document.createElement('canvas');c.width=c.height=W;
  const ctx=c.getContext('2d');ctx.drawImage(img,0,0);
  const rgba=ctx.getImageData(0,0,W,W).data, out=new Uint8Array(W*W);
  for(let p=0;p<out.length;p++)out[p]=rgba[p*4];
  return out;
 })());
 return cache.get(id);
}
const stops=[[16,30,53],[23,98,118],[57,170,156],[237,215,113],[255,244,202]];
const colors=Array.from({length:256},(_,q)=>{
 const z=q/255*4,a=Math.min(3,Math.floor(z));
 return stops[a].map((c,k)=>Math.round(c+(stops[a+1][k]-c)*(z-a)));
});
const gray=colors.map(([r,g,b])=>{const l=Math.round((r+2*g+b)*.12);return [l,l+8,l+15]});
function draw(id,box,tag,active,ref,method,zoom){
 const canvas=el(id), ctx=canvas.getContext('2d'), [x,y,w]=box;
 canvas.width=canvas.height=w;canvas.dataset.zoom=zoom;
 canvas.setAttribute('aria-label',id==='difference'?'阈值翻转':id==='reference'?el('left').textContent:el('right').textContent);
 const frame=ctx.createImageData(w,w), rgba=frame.data, d=zoom?1:3;
 let up=0,down=0;
 for(let j=0;j<w;j++)for(let i=0;i<w;i++){
  const p=(y+j)*W+x+i,t=tag[p],offset=4*(j*w+i),selected=active[t];
  const edge=t&&selected&&(tag[p-d]!==t||tag[p+d]!==t||tag[p-d*W]!==t||tag[p+d*W]!==t);
  const a=ref[p],b=method[p];
  let color;
  if(id==='difference'){
   color=gray[a];
   if(selected&&(a<128)!==(b<128)){
    if(b>=128){color=[234,99,45];up++}else{color=[18,173,207];down++}
   }else if(edge)color=[207,217,211];
  }else color=edge?[255,255,255]:colors[id==='reference'?a:b];
  rgba[offset]=color[0];rgba[offset+1]=color[1];rgba[offset+2]=color[2];rgba[offset+3]=255;
 }
 ctx.putImageData(frame,0,0);
 if(id==='difference'){canvas.dataset.up=up;canvas.dataset.down=down}
 canvas.onclick=e=>{
  if(zoom){el('scope').value='all';render();return}
  const r=canvas.getBoundingClientRect();
  const at=tag[Math.floor((e.clientY-r.top)*W/r.height)*W+Math.floor((e.clientX-r.left)*W/r.width)];
  if(at){el('scope').value=at-1;render()}
 };
}
function table(d,r,ref,k){
 const body=el('scores');body.replaceChildren();
 for(const [id,title] of Object.entries(names)){
  const v=r.methods[id],g=v.geometry,a=v[ref],tr=body.insertRow();
  tr.dataset.method=id;tr.dataset.active=k===id;
  const b=document.createElement('button');b.textContent=title;
  b.setAttribute('aria-pressed',id===k);b.onclick=()=>{el('method').value=id;render()};
  tr.insertCell().append(b);
  for(const value of [fmt(g?.rmse,3),fmt(g?.surface_rmse,3),fmt(a.mae),num(a.flips),pct(a.flips,r.pixels),fmt(v.supervision?.f05)]){
   const cell=tr.insertCell();
   cell.textContent=value;cell.dataset.label=body.parentElement.tHead.rows[0].cells[cell.cellIndex].textContent;
  }
 }
 const m=r.methods[k].supervision;
 txt('evidence',d.t2?'T2 无监督标签，F₀.₅ 不适用。两种参考均是模型响应。':
  !r.supervised?'当前孔芯没有监督像素，F₀.₅ 无法计算。':
  names[k]+' · 监督范围内真阳性 '+num(m.tp)+'，假阳性 '+num(m.fp)+'，假阴性 '+num(m.fn)+'，真阴性 '+num(m.tn)+'。F₀.₅ 更重视精确率，只适用于该监督范围。');
}
async function render(){
 const ticket=++revision, d=sets[version], key=el('scope').value, k=el('method').value, ref=el('ref').value;
 const r=d.scopes[key], a=r.methods[k][ref], zoom=!!r.crop;
 el('plates').dataset.ready='pending';
 for(const b of el('versions').children)b.setAttribute('aria-pressed',Number(b.dataset.version)===version);
 for(const b of el('holes').children)b.setAttribute('aria-pressed',b.dataset.id===key);
 const phase=d.title==='T2 校准后'?'T2 事后校准 · 只修正画布中心，沿用原候选网格。':
  d.title==='T2 初始'?'T2 历史对照 · 固定半像素原点。':'T2 补充实验。';
 txt('limits',d.t2?phase+'未使用监督标签。只比较模型响应和几何，尚未验证生产导出。':
 '历史版 · 配准已被替代。w035 参与过模型训练，监督范围有限，F₀.₅ 不能表示文字识别准确率。');
 txt('where',zoom?code(key)+' 号 · '+r.shape+' · 网格行 '+r.y+'，列 '+r.x:
  key==='full'?'完整视野 · 1024 × 1024':r.indices.length+' 处孔芯合计');
 txt('counts',(r.nodes?r.nodes+' 个节点 · ':'')+num(r.pixels)+' 像素 · '+(d.t2?'无监督标签':'监督 '+num(r.supervised)+' 像素'));
 txt('left',names[ref]);txt('right',names[k]);txt('mae','MAE '+fmt(a.mae));
 txt('flip',num(a.flips)+' 像素 · '+pct(a.flips,r.pixels));txt('up',num(a.up));txt('down',num(a.down));
 txt('hint',zoom?'三图同步放大，点击任一图返回九孔':'点击孔芯或选择原编号，同步放大三图');
 txt('compare','相对 '+names[ref]+' · 点选方法切换图像');
 txt('availability',zoom?['mend','vc','gapfill'].map(m=>names[m]+' '+(r.allow[m]?(m==='vc'?'填全':'通过'):'拒绝')).join('　'):'');
 const ctl=d.scopes.full.methods.intact.archive;
 const changed=d.changed==null?'':('完整网格重渲染与官方存档有 '+num(d.changed)+' 个灰度值不同。');
 txt('control',changed+'两种参考在全视野的响应 MAE 为 '+fmt(ctl.mae,5)+'，翻转 '+num(ctl.flips)+' 像素。');
 txt('source','本机来源 · '+d.source+'　/　9.362 微米 CT · ink_9um · w035');
 table(d,r,ref,k);
 const [tag,base,v]=await Promise.all(['tags',ref,k].map(id=>decode(version,id)));
 if(ticket!==revision)return;
 const active=new Array(10).fill(key==='full');
 for(const i of r.indices||[])active[i+1]=true;
 for(const id of ['reference','candidate','difference'])draw(id,r.crop||[0,0,W],tag,active,base,v,zoom);
 const delta=el('difference').dataset;
 if(Number(delta.up)!==a.up||Number(delta.down)!==a.down)throw Error('Threshold map mismatch');
 el('plates').dataset.ready=[version,key,k,ref].join('/');
}
render();
</script>
</html>
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--historical", type=Path, default=HISTORICAL)
    parser.add_argument("--t2", type=Path, default=T2)
    parser.add_argument("--extra-t2", type=Path)
    write_gallery(**vars(parser.parse_args()))
