import { expect, test } from '@playwright/test';
import { pageLogin, evidencePath } from './auth-helpers';

test('Urban Lab reviews the exact snapshot across all horizons and roles', async ({page,browser})=>{
  const seconds=Number(process.env.URBAN_SOAK_SECONDS ?? (process.env.VIEWER_LONG_REPLAY==='1'?30:10));
  if (!Number.isInteger(seconds) || seconds<10 || seconds>1800) throw new Error('Invalid replay duration');
  test.setTimeout(200_000+seconds*1000);
  const errors:string[]=[];
  page.on('pageerror',e=>errors.push(e.message));
  expect((await page.request.get('/api/urban-lab')).status()).toBe(401);
  await pageLogin(page);
  const pending = page.waitForResponse(r=>r.url().endsWith('/api/urban-lab'));
  await page.getByRole('link',{name:/Urban ADAS Lab/}).click();
  const data = await (await pending).json();
  expect(data.report.downstream_allowed).toBe(false);
  expect((await page.request.get('/api/urban-lab/live')).status()).toBe(200);
  await page.getByRole('button',{name:'Theo dõi GPU'}).click();
  await expect(page.getByText(/Đang chờ worker GPU/)).toBeVisible();
  if (process.env.VIEWER_TEST_LIVE==='1') {
    // Start observing before the first image arrives. A separate visibility
    // assertion polls with backoff and can timestamp a frame long after paint.
    const count=seconds*10+1;
    const measurements=await page.evaluate(async(count)=>{
      const observed=new Set<number>();
      // Bound the browser-minus-worker clock offset without assuming symmetric
      // request latency. Reject inconsistent bounds instead of dropping samples.
      async function bounds() {
        let low=-Infinity,high=Infinity;
        for (let i=0;i<6;i++) {
          const start=performance.now();
          const response=await fetch('/api/urban-lab/live/clock',{cache:'no-store'});
          if (!response.ok) throw new Error('Clock probe failed');
          const server=(await response.json()).monotonic_ms;
          const end=performance.now();
          low=Math.max(low,start-server);
          high=Math.min(high,end-server);
        }
        if (!(low<=high)) throw new Error('Inconsistent monotonic clocks');
        return {low,high};
      }
      const initial=await bounds();
      const ticks:number[]=[];
      const shown:number[]=[], sequence:number[]=[];
      let until=performance.now()+90000;
      while (performance.now()<until && shown.length<count) {
        await new Promise(requestAnimationFrame);
        const live=document.querySelector('[data-testid="live-frame"]');
        const stamp=Number(live?.getAttribute('data-tick'));
        const images=document.querySelectorAll<HTMLImageElement>('img[alt$="GPU"]');
        if (stamp && !observed.has(stamp) && images.length===2 &&
            live?.getClientRects().length && Array.from(images).every(img=>img.complete && img.naturalWidth===200 && img.getClientRects().length)) {
          if (!shown.length) until=performance.now()+count*100+4000;
          observed.add(stamp);
          ticks.push(stamp);
          shown.push(performance.now());
          sequence.push(Number(document.querySelector('[data-testid="live-frame"]')?.getAttribute('data-seq')));
        }
      }
      const final=await bounds();
      if (Math.max(initial.low,final.low)>Math.min(initial.high,final.high))
        throw new Error('Clock alignment changed during replay');
      const low=Math.min(initial.low,final.low), high=Math.max(initial.high,final.high);
      const delays=shown.map((t,i)=>t-ticks[i]-low);
      return {delays,shown,sequence,ticks,initial,final,uncertainty:high-low};
    },count);
    console.log('Live cadence',JSON.stringify(measurements));
    expect(measurements.shown).toHaveLength(count);
    const sorted=[...measurements.delays].sort((a,b)=>a-b);
    expect(sorted[0]-measurements.uncertainty).toBeGreaterThanOrEqual(0);
    expect(sorted[Math.ceil((count-1)*.95)]).toBeLessThan(100);
    expect(sorted[count-1]).toBeLessThan(100);
    expect(measurements.sequence.every((n,i)=>n===measurements.sequence[0]+i)).toBe(true);
    expect(Math.abs(measurements.shown[count-1]-measurements.shown[0]-(count-1)*100)).toBeLessThan(100);
    expect(Math.max(...measurements.shown.slice(1).map((s,i)=>s-measurements.shown[i]))).toBeLessThan(200);
  }
  await page.getByRole('button',{name:'Ngắt theo dõi'}).click();
  const main=page.getByRole('main');
  const dropdown=page.getByLabel('Cửa sổ dự báo');
  await expect(dropdown.locator('option')).toHaveCount(26);
  for (const [idx,w] of data.report.windows.entries()) {
    await dropdown.selectOption(String(idx));
    for (const [h,name] of ['Hiện tại','+0,5 s','+1,0 s','+1,5 s'].entries()) {
      await page.getByRole('button',{name,exact:true}).click();
      await expect(page.getByTestId('maps')).toHaveAttribute('data-window',w.token+'-'+h);
      await expect(page.getByAltText('Occupancy theo thời gian')).toHaveAttribute('src',w.maps[h].src);
    }
  }
  await page.getByRole('checkbox',{name:'Vận tốc'}).uncheck();
  await expect(main.locator('svg')).toHaveCount(0);
  await page.getByRole('checkbox',{name:'Vận tốc'}).check();
  await page.getByText('Ca khó nhất',{exact:true}).click();
  expect(data.report.windows[Number(await dropdown.inputValue())].score).toBe(
    Math.max(...data.report.windows.map((w:{score:number})=>w.score)));
  await page.getByLabel('Frame video').press('End');
  const length=data.report.motion.length;
  await expect(main).toContainText('Frame '+length+' / '+length);
  await page.getByLabel('Frame video').press('Home');
  await page.getByLabel('Frame video').press('ArrowRight');
  await page.getByRole('button',{name:'+0,5 s'}).click();
  await expect.poll(()=>main.locator('img').evaluateAll(nodes=>nodes.every(i=>(i as HTMLImageElement).naturalWidth>0))).toBe(true);
  await page.evaluate(()=>window.scrollTo(0,0));
  await page.screenshot({path:evidencePath('urban-desktop.png'),fullPage:true});
  await page.setViewportSize({width:390,height:840});
  expect(await page.evaluate(()=>document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
  await page.screenshot({path:evidencePath('urban-mobile.png'),fullPage:true});
  await page.getByLabel('Nhận xét').fill('Ghi lại kết quả QA');
  await page.getByRole('button',{name:'Tạo bản nháp'}).click();
  await expect(page.getByRole('button',{name:'Gửi duyệt'})).toBeDisabled();
  await page.getByLabel('Nhận xét').fill('Yêu cầu kiểm tra');
  await page.getByRole('button',{name:'Gửi duyệt'}).click();
  await expect(main).toContainText('Đang chờ duyệt');
  const reviewer=await browser.newPage({baseURL:process.env.VIEWER_URL});
  try {
    await pageLogin(reviewer,'reviewer');
    expect((await reviewer.request.get('/api/urban-lab/live')).status()).toBe(403);
    await reviewer.goto('/urban-lab?fingerprint='+data.fingerprint);
    await reviewer.getByLabel('Nhận xét').fill('Đã kiểm tra bản QA');
    await reviewer.getByRole('button',{name:'Duyệt phân tích'}).click();
    await expect(reviewer.getByRole('main')).toContainText('Đã duyệt phân tích');
    await page.reload();
    await expect(main).toContainText('Đã kiểm tra bản QA');
    expect((await (await page.request.get('/api/urban-lab')).json()).review.permissions.export).toBe(false);
  } finally { await reviewer.close(); }
  expect(errors).toEqual([]);
});
