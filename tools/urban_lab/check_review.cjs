// Run from the repository root with Node and the viewer's Playwright install.
const path = require('node:path');
const fs = require('node:fs');
const {pathToFileURL} = require('node:url');
const assert = require('node:assert/strict');
const root = path.join(__dirname, '../..');
const cache = path.join(root, '.cache');
if (fs.existsSync(path.join(cache, 'ms-playwright')))
  process.env.PLAYWRIGHT_BROWSERS_PATH ||= path.join(cache, 'ms-playwright');
process.env.LD_LIBRARY_PATH = [path.join(cache,'browser-libs/usr/lib/x86_64-linux-gnu'), process.env.LD_LIBRARY_PATH].filter(Boolean).join(':');
const {chromium} = require(path.join(root,'web/frontend/node_modules/playwright'));

(async () => {
  const [file, reportFile] = process.argv.slice(2);
  const {windows} = JSON.parse(fs.readFileSync(reportFile));
  const browser = await chromium.launch({headless:true});
  try {
    const page = await browser.newPage({viewport:{width:1360,height:920}});
    const errors = [];
    page.on('pageerror',e=>errors.push(e.message));
    page.on('request',r=>{if (/^https?:/.test(r.url())) errors.push('Unexpected network request')});
    await page.goto(pathToFileURL(path.resolve(file)).href);
    assert.equal(await page.locator('option').count(), windows.length);
    for (let i=0; i<windows.length; i++) {
      await page.selectOption('select', String(i));
      for (let h=0; h<4; h++) {
        await page.locator('#clock button').nth(h).click();
        await page.waitForFunction(key=>document.querySelector('canvas').dataset.rendered===key,
          windows[i].anchor_sample_token+'-'+h);
      }
    }
    await page.uncheck('#vectors');
    await page.check('#vectors');
    await page.click('#worst');
    const hardest = windows.reduce((a,b)=>a.hard_case_scoring.total_hard_case_score>=b.hard_case_scoring.total_hard_case_score?a:b);
    assert.equal(await page.textContent('#token'),hardest.anchor_sample_token);
    await page.locator('#timeline').press('End');
    await page.waitForFunction(()=>Array.from(document.images).every(x=>x.complete && x.naturalWidth>0));
    const count = 1+Number(await page.locator('#timeline').getAttribute('max'));
    assert.ok(count>1);
    assert.ok((await page.textContent('#videoIndex')).startsWith('Frame '+count+' / '+count));
    assert.ok([3,4].includes(await page.locator('#variants tr').count()));
    assert.match(await page.textContent('#coverage'),/90%/);
    assert.match(await page.textContent('#audit'),/ECE/);
    if (await page.isVisible('#stress')) assert.equal(await page.locator('#sensors tr').count(),4);
    await page.locator('#timeline').press('Home');
    await page.screenshot({path:path.join(path.dirname(file),'review-desktop.png'),fullPage:true});
    await page.setViewportSize({width:390,height:840});
    assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
    await page.screenshot({path:path.join(path.dirname(file),'review-mobile.png'),fullPage:true});
    assert.deepEqual(errors,[]);
    console.log(windows.length*4,'rendered maps, motion, ranking, mobile viewport and local-only requests passed');
  } finally {
    await browser.close();
  }
})().catch(e=>{ console.error(e);process.exitCode=1 });
