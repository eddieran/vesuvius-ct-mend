// NODE_PATH=../mosaiclab/mosaiclab/website/node_modules node check-ink-bridge.cjs <gallery>
const assert=require('node:assert/strict');
const {readFileSync}=require('node:fs');
const {createHash}=require('node:crypto');
const {resolve}=require('node:path');
const {pathToFileURL}=require('node:url');
const {chromium}=require('playwright');
const root=resolve(process.argv[2]);
const read=p=>readFileSync(resolve(root,p));
for(const line of read('manifest.sha256').toString().trim().split('\n')){
 const [hash,rel]=line.split('  ');
 assert.equal(createHash('sha256').update(read(rel)).digest('hex'),hash);
}
const sets=JSON.parse(read('reports/summary.json'));
assert([2,3].includes(sets.length));
const num=n=>n.toLocaleString('en-US'),fmt=(n,d=4)=>n==null?'—':n.toFixed(d);
const ratio=(n,d)=>d?(100*n/d).toFixed(2)+'%':'—';
const methods=['mend','vc','gapfill','prior','intact','archive'];

async function check(page,v,key,method,ref){
 const data=sets[v], region=data.scopes[key], delta=region.methods[method][ref];
 await page.waitForFunction(x=>document.getElementById('plates').dataset.ready===x,
                           [v,key,method,ref].join('/'));
 const shown=await page.evaluate(()=>{
  const el=id=>document.getElementById(id);
  return {
   values:Object.fromEntries(Array.from(el('scores').rows,tr=>[tr.dataset.method,Array.from(tr.cells,c=>c.textContent).slice(1)])),
   active:el('scores').querySelector('[data-active=true]').dataset.method,
   scope:el('scope').value,version:el('versions').querySelector('[aria-pressed=true]').dataset.version,
   counts:el('counts').textContent,limits:el('limits').textContent,flips:el('flip').textContent,
   up:el('up').textContent,down:el('down').textContent,mae:el('mae').textContent,
   tag:el('holes').querySelector('[aria-pressed=true]')?.dataset.id??null,
   sizes:Array.from(document.querySelectorAll('canvas'),c=>[c.width,c.height,c.dataset.zoom]),
   fit:document.documentElement.scrollWidth<=innerWidth,
   source:el('source').textContent,evidence:el('evidence').textContent
  };
 });
 assert(shown.fit,'horizontal overflow '+[v,key,method,ref]);
 assert.equal(shown.active,method);
 assert.equal(shown.scope,key);
 assert.equal(shown.version,String(v));
 assert(shown.source.includes(data.source));
 assert.equal(shown.tag,region.crop?key:null);
 const side=region.crop?region.crop[2]:1024;
 assert.deepEqual(shown.sizes,Array(3).fill([side,side,String(!!region.crop)]));
 assert(shown.counts.includes(num(region.pixels)+' 像素'));
 assert.equal(shown.up,num(delta.up));
 assert.equal(shown.down,num(delta.down));
 assert.equal(delta.up+delta.down,delta.flips);
 assert.equal(shown.flips,num(delta.flips)+' 像素 · '+ratio(delta.flips,region.pixels));
 assert.equal(shown.mae,'MAE '+fmt(delta.mae));
 assert.equal(data.t2,v>0);
 if(data.t2){
  assert.equal(region.supervised,null);
  assert(shown.limits.includes('未使用监督标签'));
  if(data.hashes['reports/centering.json'])assert(shown.limits.includes('事后校准'));
  else if(v===1)assert(shown.limits.includes('历史对照'));
  assert(shown.evidence.includes('不适用'));
 }else{
  assert(shown.counts.includes('监督 '+num(region.supervised)+' 像素'));
  if(!region.supervised)assert(shown.evidence.includes('无法计算'));
 }
 for(const k of methods){
  const row=region.methods[k],d=row[ref];
  if(data.t2)assert.equal(row.supervision,null);
  assert.deepEqual(shown.values[k],[
   fmt(row.geometry?.rmse,3),fmt(row.geometry?.surface_rmse,3),fmt(d.mae),
   num(d.flips),ratio(d.flips,region.pixels),fmt(row.supervision?.f05)
  ]);
 }
}
async function verify(page,width){
 await page.setViewportSize({width,height:960});
 await page.goto(pathToFileURL(resolve(root,'index.html')).href);
 await check(page,0,'common','mend','intact');
 if(process.env.SNAPSHOTS)await page.screenshot({path:resolve(process.env.SNAPSHOTS,'ink-'+width+'.png'),fullPage:true});
 assert.equal(await page.locator('#versions button').count(),sets.length);
 assert.equal(await page.locator('#holes button').count(),9);
 for(const [v,d] of sets.entries()){
  await page.click('[data-version="'+v+'"]');
  await page.selectOption('#scope','common');
  await page.selectOption('#method','mend');
  await page.selectOption('#ref','intact');
  await check(page,v,'common','mend','intact');
  const [x,y,n]=d.scopes[0].crop;
  await page.locator('#candidate').evaluate((c,[x,y])=>{
   const r=c.getBoundingClientRect();
   c.dispatchEvent(new MouseEvent('click',{clientX:r.left+r.width*x/1024,clientY:r.top+r.height*y/1024}));
  },[x+n/2,y+n/2]);
  await check(page,v,'0','mend','intact');
  await page.click('#reference');
  await check(page,v,'all','mend','intact');
  for(let i=0;i<9;i++){
   const k=methods[i%4];
   await page.click('#holes [data-id="'+i+'"]');
   await page.click('#scores [data-method="'+k+'"] button');
   await check(page,v,String(i),k,'intact');
  }
  await page.selectOption('#ref','archive');
  await check(page,v,'8','mend','archive');
  await page.selectOption('#scope','full');
  for(const k of methods){
   await page.selectOption('#method',k);
   await check(page,v,'full',k,'archive');
  }
 }
}
(async()=>{
 const browser=await chromium.launch({headless:true,channel:'chrome'});
 try{
  const page=await browser.newPage({offline:true,acceptDownloads:false});
  const errors=[];
  page.on('pageerror',e=>errors.push(String(e)));
  page.on('request',r=>{if(!r.url().startsWith('file:')&&!r.url().startsWith('data:'))errors.push(r.url())});
  page.setDefaultTimeout(9000);
  for(const w of [1280,390]){
   await verify(page,w);
   assert.deepEqual(errors,[]);
   console.log('PASS offline Chrome',browser.version(),w,sets.length,'datasets, 9 cores, 6 methods');
  }
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
