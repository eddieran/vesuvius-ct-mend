// Optional local browser regression. Usage: node prize_natural_check.cjs REVIEW
const assert = require('node:assert/strict')
const fs = require('node:fs')
const {resolve} = require('node:path')
const {pathToFileURL} = require('node:url')
const {chromium} = require('playwright')
const folder = resolve(process.argv[2])
const rows = JSON.parse(fs.readFileSync(resolve(folder, 'report.json'))).rows
const location = pathToFileURL(resolve(folder, 'index.html')).href

async function check(browser, width) {
  const page = await browser.newPage({offline:true, viewport:{width,height:1050}})
  const errors = []
  page.on('pageerror', e=>errors.push(e.message))
  page.on('request', req=>{if (!req.url().startsWith('file:')) errors.push(req.url())})
  await page.goto(location)
  await page.waitForFunction('ready')
  assert.equal(await page.inputValue('#site'), '814-25')
  assert.equal(await page.innerText('#xylabel'), 'XY · Z 3159')
  assert.match(await page.innerText('#distance'), /^23.54 voxels/)
  const xy = async()=> (await page.locator('#xy').screenshot()).toString('base64')
  const before = await xy()
  await page.locator('#lines').uncheck()
  assert.notEqual(await xy(), before)
  await page.locator('#lines').check()
  assert.equal(await xy(), before)
  await page.click('#prev')
  assert.equal(await page.innerText('#xylabel'), 'XY · Z 3158')
  await page.click('#jump')
  assert.equal(await xy(), before)
  if (process.argv[3]) await page.screenshot({path:resolve(process.argv[3], width+'.png'),fullPage:true})
  for (const row of rows) {
    await page.selectOption('#site',row.key)
    if (row.planes) {
      await page.waitForFunction('ready')
      assert.equal(await page.getAttribute('#slide','max'),String(row.planes-1))
      for (const index of [0, row.planes-1]) {
        const z = await page.evaluate(i=>{go(i);return data.frames[i][2]},index)
        assert.equal(await page.innerText('#xylabel'),'XY · Z '+z)
      }
      assert.equal(await page.locator('#next').isDisabled(),true)
    } else assert.equal(await page.isVisible('#review'),false)
    assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth),false)
  }
  assert.deepEqual(errors,[])
  await page.close()
  console.log(width,rows.length,'gaps checked offline')
}

;(async()=>{
  const browser=await chromium.launch({channel:'chrome',headless:true})
  try { for(const width of [1350,390]) await check(browser,width) }
  finally { await browser.close() }
})().catch(error=>{console.error(error);process.exitCode=1})
