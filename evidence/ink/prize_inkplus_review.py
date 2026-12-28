"""Build two local, offline documents. The voting document contains no answer key."""

import base64
import io
import json
import random

import numpy as np
from PIL import Image

from prize_inkplus_data import WORK, sites
from prize_inkplus_run import seal
from prize_inkplus_score import GROUPS, check_seals, labels
from sources import sha

STYLE = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data:">
<title>PHerc. 139 · Stroke audit</title>
<style>
*{box-sizing:border-box}body{background:#f7f6f1;color:#192927;font:17px/1.45 system-ui,sans-serif;margin:auto;max-width:810px;padding:3vh 20px}
h1{font:normal clamp(28px,6vw,44px)/1.14 Georgia,serif;margin:.35em 0}
nav{display:flex;gap:10px;flex-wrap:wrap;margin:14px 0}
button,input{font:inherit;padding:.55em .8em;max-width:100%;border-radius:7px;border:1px solid #236864;background:none;color:#204d49;cursor:pointer}
button:hover,button:focus-visible,button.active{background:#205752;color:white}
figure{margin:0;min-width:0}
section{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}
img{display:block;image-rendering:pixelated;width:100%;aspect-ratio:1;background:#202d2c}
header,small{font:13px/1.6 system-ui;letter-spacing:.02em;color:#496563}
figcaption{margin-top:.4em}
footer{margin-top:1.3em;border-top:1px solid #ccd7ce;padding-top:1em}
progress{width:100%;accent-color:#2c736c}
a{color:#185653}
[hidden]{display:none}
</style><header>Vesuvius Challenge &nbsp; / &nbsp; PHerc. 139 &nbsp; / &nbsp; w035</header>
"""
FOOT = """<footer><small>Public CT and annotations by Giorgio Angelotti et al. and Vesuvius Challenge, CC BY-NC 4.0.
Cropped and rendered predictions on simulated gaps. Local research only. This page has no network access.</small></footer></html>"""

VOTE = """<h1>Which mask shows clearer strokes?</h1>
<p>White indicates predicted ink. Each pair covers the same 100 × 100 pixels.
Use <b>Neither</b> if neither side has a legible stroke. Choose <b>Tie</b> for equally clear strokes.
Judge continuity and shape, without guessing the letters.</p>
<div id="status" aria-live="polite"></div><progress id="meter" value="0" max="120"></progress>
<section><figure><img id="left" alt="Prediction A"><figcaption>A</figcaption></figure>
<figure><img id="right" alt="Prediction B"><figcaption>B</figcaption></figure></section>
<nav id="choices"><button>A</button><button>B</button><button>Tie</button><button>Neither</button></nav>
<nav><button id="back">Previous</button><button id="save">Save choices</button>
<a id="key" hidden href="answers.html">Inspect completed review</a></nav>
<small>Use keys 1–4 to vote. Save choices before closing. To continue, reopen your file below.</small>
<input id="resume" type="file" accept=".json" aria-label="Resume review">
<script>
const data=PAIRS, study='STUDY', pick=['A','B','Tie','Neither'];
let votes=[],i=0;
const by=id=>document.getElementById(id);
function show(){
 const done=i===data.length;
 by('meter').value=votes.length;
 by('status').textContent=done?'Complete. Save your choices, then load them on the answer page.':'Pair '+(i+1)+' of '+data.length;
 const pair=data[Math.min(i,data.length-1)];
 by('left').src=pair[0];by('right').src=pair[1];
 by('key').hidden=!done;by('choices').hidden=done;
 by('back').disabled=i===0;
 [...by('choices').children].forEach((b,k)=>b.classList.toggle('active',votes[i]===pick[k]));
}
function cast(k){if(i<data.length){votes[i++]=pick[k];show()}}
[...by('choices').children].forEach((b,k)=>b.onclick=()=>cast(k));
onkeydown=e=>{if(!e.repeat&&!e.metaKey&&!e.altKey&&!e.ctrlKey&&/^[1-4]$/.test(e.key))cast(+e.key-1)};
by('back').onclick=()=>{i=Math.max(0,i-1);show()};
by('save').onclick=()=>{
 const url=URL.createObjectURL(new Blob([JSON.stringify({study,votes})],{type:'application/json'}));
 const a=document.createElement('a');a.href=url;a.download='stroke-choices.json';a.click();
 setTimeout(()=>URL.revokeObjectURL(url),1000);
};
by('resume').onchange=async e=>{
 try{
  const q=JSON.parse(await e.target.files[0].text());
  if(q.study!==study||!Array.isArray(q.votes)||q.votes.length>data.length||!q.votes.every(x=>pick.includes(x)))throw Error();
  votes=q.votes.slice();i=votes.length;show()
 }catch{by('status').textContent='Select a valid choices file from this study.'}
};
show()
</script>"""

ANSWERS = """<h1>Review the completed choices</h1>
<p>Load all 120 choices. The tally measures visual preference. A vote cannot establish a correct reading.</p>
<input type="file" id="load" accept=".json" aria-label="Load completed choices">
<p id="status" aria-live="polite"></p><article hidden id="review">
<nav><button id="back">Previous</button><button id="next">Next</button></nav><p id="site"></p>
<section><figure><img id="a" alt="Prediction A"><figcaption id="la"></figcaption></figure>
<figure><img id="b" alt="Prediction B"><figcaption id="lb"></figcaption></figure>
<figure><img id="ref" alt="Annotation"><figcaption>White ink · Black supervised background · Grey unknown</figcaption></figure></section></article>
<script>
const keys=ANSWERS, study='STUDY', names=['CT Mend','VC3D'];
let i=0;
const by=id=>document.getElementById(id);
by('load').onchange=async e=>{
 by('review').hidden=true;
 try{
  const q=JSON.parse(await e.target.files[0].text());
  if(q.study!==study||!Array.isArray(q.votes)||q.votes.length!==120||!q.votes.every(x=>['A','B','Tie','Neither'].includes(x)))throw Error();
  let tally=[0,0,0,0];
  q.votes.forEach((x,k)=>{tally[x==='Tie'?2:x==='Neither'?3:(keys[k].flip^(x==='B'?1:0))]++});
  by('status').textContent=['CT Mend','VC3D','Tie','Neither'].map((k,j)=>k+' '+tally[j]).join('  /  ');
  function show(){
   const r=keys[i];by('site').textContent='Pair '+(i+1)+' · '+r.loc+' · Chosen '+q.votes[i];
   by('a').src=r.pair[0];by('b').src=r.pair[1];by('ref').src=r.ref;
   by('la').textContent='A · '+names[r.flip];by('lb').textContent='B · '+names[1-r.flip];
   by('back').disabled=i===0;by('next').disabled=i===119;
  }
  i=0;by('back').onclick=()=>{if(i>0)i--;show()};by('next').onclick=()=>{if(i<119)i++;show()};
  by('review').hidden=false;show()
 }catch{by('status').textContent='A matching, complete file is required.'}
};
</script>"""


def order(seed):
    rng = random.Random(seed)
    jobs = []
    for group in GROUPS:
        ids = [i for i, r in enumerate(sites()) if r["group"] == group]
        rng.shuffle(ids)
        jobs.extend((i, int(j >= 15)) for j, i in enumerate(ids))
    rng.shuffle(jobs)
    return jobs


def png(a):
    b = io.BytesIO()
    Image.fromarray(a.astype("uint8")).save(b, format="PNG")
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


def main():
    check_seals()
    check_seals(True)
    rows = list(sites())
    ink, valid = labels()
    seed = sha(WORK / "masked.sha256")
    display = []
    for i, flip in order(seed):
        r = rows[i]
        y, x = r["y"] * 20, r["x"] * 20
        box = np.s_[y - 50 : y + 50, x - 50 : x + 50]
        ref = png(np.where(valid[box], ink[box] * 255, 120))
        with np.load(WORK / f"masked/{i:03}.npz", allow_pickle=False) as scores:
            pair = [png((scores[k] >= 0.5) * 255) for k in ("mend", "vc")]
        display.append(
            {
                "pair": pair[::-1] if flip else pair,
                "loc": f"{r['group']} · row {r['y']} · column {r['x']}",
                "flip": flip,
                "ref": ref,
            }
        )
    html = VOTE.replace("STUDY", seed).replace(
        "PAIRS", json.dumps([r["pair"] for r in display])
    )
    keys = ANSWERS.replace("STUDY", seed).replace("ANSWERS", json.dumps(display))
    dest = WORK / "review"
    dest.mkdir(exist_ok=True)
    seal(dest / "index.html", STYLE + html + FOOT)
    seal(dest / "answers.html", STYLE + keys + FOOT)


if __name__ == "__main__":
    main()
