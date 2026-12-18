import {test,expect} from '@playwright/test';
import {pageLogin,evidencePath} from './auth-helpers';
import {readFileSync,renameSync,writeFileSync} from 'node:fs';
import {execFile} from 'node:child_process';
import {promisify} from 'node:util';
import path from 'node:path';

test('Drone evidence is reviewed separately from live frames',async({page,browser})=>{
  test.setTimeout(150000);
  await pageLogin(page);
  await page.goto('/drone-live');
  await expect(page.getByTestId('drone-state')).toBeVisible();
  const fixture=path.join(process.env.DRONE_V3_ROOT!,'live.json');
  expect(process.env.DRONE_V3_ROOT).toMatch(/\/drone-qa-[^/]+$/);
  const frame=JSON.parse(readFileSync(fixture,'utf8'));
  const advance=()=>{
    frame.sequence+=1;
    frame.us+=100000;
    writeFileSync(fixture+'.tmp',JSON.stringify(frame));
    renameSync(fixture+'.tmp',fixture);
  };
  advance();
  await expect(page.getByTestId('drone-state')).toContainText('#'+frame.sequence+' ·');
  if(frame.seed){
    await expect.poll(()=>page.locator('figure img').first().evaluate(el=>(el as HTMLImageElement).naturalWidth)).toBe(200);
  }
  await page.getByText('Lưu khung để duyệt').click();
  const link=await page.getByTestId('drone-review-link').getAttribute('href');
  const id=link!.split('=')[1];
  advance();
  writeFileSync(evidencePath('fingerprint.txt'),id);
  const reviewer=await browser.newPage({baseURL:new URL(page.url()).origin});
  await pageLogin(reviewer,'reviewer');
  expect((await reviewer.request.get('/api/drone/live')).status()).toBe(403);
  expect((await reviewer.request.get('/api/drone/snapshot?fingerprint='+id)).ok()).toBe(false);
  for(const [action,state] of [['Tạo hồ sơ','draft'],['Gửi duyệt','submitted']]){
    await page.getByLabel('Nhận xét').fill('Telemetry QA');
    await page.getByText(action,{exact:true}).click();
    await expect(page.getByText('Hồ sơ · '+state)).toBeVisible();
  }
  await reviewer.goto(link!);
  if(process.env.DRONE_V4_REVIEW==='1'){
    await expect(reviewer.getByTestId('oem-v4')).toBeVisible();
    await expect(reviewer.locator('[data-testid=oem-v4] tbody tr')).toHaveCount(3);
  }
  await expect(reviewer.getByTestId('drone-state')).toContainText('#'+(frame.sequence-1)+' ·');
  await reviewer.getByLabel('Nhận xét').fill('Reviewed simulation only');
  await reviewer.getByText('Phê duyệt',{exact:true}).click();
  await expect(reviewer.getByText('Hồ sơ · approved')).toBeVisible();
  await reviewer.close();
});

const cases=process.env.DRONE_QA_PAIR==='1'?['cpp','after','ws']:['configured'];
if(process.env.DRONE_QA_LIVE==='1')for(const variant of cases)test('Paced GPU replay to decoded maps '+variant,async({page})=>{
  test.setTimeout(240000);
  const root=process.env.DRONE_V3_ROOT!;
  expect(root).toMatch(/\/drone-qa-[^/]+$/);
  const count=Number(process.env.DRONE_QA_COUNT||301);
  expect(Number.isInteger(count)&&count>=2&&count<=18001).toBeTruthy();
  test.setTimeout(240000+count*110);
  // Node hrtime and Python monotonic use CLOCK_MONOTONIC on this Linux host.
  // Bracket performance.now() before and after replay. Reject a drifting clock.
  async function syncClock(){
    const probes=[];
    for(let i=0;i<20;i++){
      const start=Number(process.hrtime.bigint())/1e6;
      const browser=await page.evaluate(()=>performance.now());
      const end=Number(process.hrtime.bigint())/1e6;
      probes.push({offset:(start+end)/2-browser,error:(end-start)/2+.1});
    }
    return probes.sort((a,b)=>a.error-b.error)[0];
  }
  const loss=Number(process.env.DRONE_QA_LOSS||0);
  await pageLogin(page);
  await page.goto('/drone-live');
  await expect(page.getByTestId('drone-state')).toBeVisible();
  await page.evaluate(()=>{
    const state=document.querySelector<HTMLElement>('[data-testid=drone-state]')!;
    const samples:number[][]=[];
    Object.assign(window,{droneSamples:samples,droneRenderTrace:[]});
    let last=state.dataset.frame;
    new MutationObserver(()=>{
      const key=state.dataset.frame;
      if(!key||key===last)return;
      last=key;
      const id=Number(state.dataset.sequence);
      const current=()=>state.dataset.frame===key;
      const maps=Array.from(document.querySelectorAll<HTMLImageElement|HTMLCanvasElement>('figure img,figure canvas'));
      // A seed preview may share a sequence with the finished prediction.
      if(!state.textContent?.match(/Tier [12]/)||maps.length<3)return;
      const received=performance.now();
      Promise.all(maps.map(img=>img instanceof HTMLImageElement?img.decode():undefined)).then(()=>{
        requestAnimationFrame(()=>{
          if(!current()||maps.some(img=>img instanceof HTMLImageElement?
            img.naturalWidth!==200||img.naturalHeight!==200:
            img.dataset.drawn!==key||img.width!==200||img.height!==200))return;
          // Record after the rendering opportunity, once the next frame starts.
          requestAnimationFrame(()=>samples.push([id,received,performance.now(),maps.length]));
        });
      }).catch(()=>{ /* superseded image is counted as missing */ });
    }).observe(state,{attributes:true,attributeFilter:['data-frame']});
  });
  const clock=await syncClock();
  const wallStart=Date.now();
  const monoStart=Number(process.hrtime.bigint())/1e6;
  let lastGap=0,maxClockJumpMs=0;
  function checkClock(){
    const gap=(Date.now()-wallStart)-(Number(process.hrtime.bigint())/1e6-monoStart);
    maxClockJumpMs=Math.max(maxClockJumpMs,Math.abs(gap-lastGap));
    lastGap=gap;
  }
  const legacy=process.env.DRONE_QA_BASELINE==='1';
  const previous=variant==='cpp'||process.env.DRONE_QA_BASELINE==='cpp';
  const protocol=variant==='ws'?'ws':process.env.DRONE_QA_PROTOCOL;
  const prefix=variant==='configured'?'':variant+'-';
  const args=protocol?['socket-eval','--protocol',protocol]:['demo','--hz','10','--preload'];
  args.push('--frames',String(count),'--loss',String(loss),'--root',root);
  const env={...process.env,URBAN_SLOW_FILL:'1',URBAN_EXTENDED:'1',URBAN_WEIGHTED_RADAR:'1',URBAN_RADAR_SIGMA:'1.9'};
  if(process.env.DRONE_QA_SINGLE==='1')args.push('--single-pass');
  const heartbeat=count>1000?setInterval(()=>{
    checkClock();
    try {
      const latest=readFileSync(path.join(root,'progress.json'),'utf8');
      writeFileSync(evidencePath(prefix+'progress.json'),latest);
    } catch(e) {
      if((e as NodeJS.ErrnoException).code!=='ENOENT')console.warn('No progress snapshot',e);
    }
  },15000):undefined;
  try {
    const {stdout,stderr}=await promisify(execFile)(legacy||previous?path.join(process.env.HOME!,'.venvs/rav25/bin/python'):'bash',
      legacy||previous?['-m',previous?'work.drone_cpp31':'work.drone_v30',...args]:['tools/run_drone_v3.sh',...args],
      {cwd:path.resolve(__dirname,'../../..'),env,timeout:180000+count*110});
    writeFileSync(evidencePath(prefix+'worker.log'),stdout+stderr);
  } finally {
    clearInterval(heartbeat);
  }
  // Exercise the stale-state transition before collecting the final rows.
  await expect(page.getByTestId('drone-state')).toContainText('Khung cuối',{timeout:10000});
  await page.waitForTimeout(200);
  const samples=await page.evaluate(()=>(window as unknown as {droneSamples:number[][]}).droneSamples);
  const rendering=await page.evaluate(()=>window.droneRenderTrace);
  writeFileSync(evidencePath(prefix+'render.json'),JSON.stringify(rendering));
  const summary=JSON.parse(readFileSync(path.join(root,'summary.json'),'utf8'));
  if(!legacy&&!previous){
    writeFileSync(evidencePath(prefix+'timeline.json'),readFileSync(path.join(root,'timeline.json')));
  }
  const endClock=await syncClock();
  const wallDurationMs=Date.now()-wallStart;
  const monotonicDurationMs=Number(process.hrtime.bigint())/1e6-monoStart;
  // Reject suspended sessions. Windows wall time is not a latency source.
  checkClock();
  const continuous=maxClockJumpMs<10000;
  const drift=Math.abs(clock.offset-endClock.offset);
  const sender=protocol?JSON.parse(readFileSync(path.join(root,'sender.json'),'utf8')):null;
  const origin=(sender?.send_monotonic_ms??summary.monotonic_ms)-clock.offset;
  const rows=samples.filter(([,t])=>t>=origin);
  const latency=rows.map(([i,,paint])=>paint-origin-100*i).sort((a,b)=>a-b);
  const unique=new Set(rows.map(([id])=>id));
  expect(rows.length).toBeGreaterThan(1);
  const receivedMs=rows.map(([i,received])=>received-origin-100*i).sort((a,b)=>a-b);
  const fps=1000*(rows.length-1)/(rows.at(-1)![2]-rows[0][2]);
  const max=latency.at(-1)!;
  const validClock=drift<clock.error+endClock.error+1;
  const ordered=rows.every(([id,,paint],i)=>id>=0&&id<count&&paint>=origin+100*id&&(!i||id>rows[i-1][0]));
  const realtime=continuous&&validClock&&ordered&&unique.size===count&&summary.frames===count&&summary.input_ticks===count&&
    Math.abs(fps-10)<.1&&max+clock.error+drift<100;
  const result={legacy,previous,sender,clock,endClock,drift,origin,summary,count,shown:rows.length,missing:count-unique.size,
    fps,realtime,continuous,wallDurationMs,monotonicDurationMs,maxClockJumpMs,
    receivedP95:receivedMs[Math.ceil(.95*rows.length)-1],p50:latency[Math.ceil(.50*rows.length)-1],
    p95:latency[Math.ceil(.95*rows.length)-1],p99:latency[Math.ceil(.99*rows.length)-1],max,
    late:latency.filter(ms=>ms>=100).length};
  writeFileSync(evidencePath(prefix+'cadence.json'),JSON.stringify({...result,rows}));
  console.log('Drone cadence',JSON.stringify(result));
  const final=JSON.parse(readFileSync(path.join(root,'live.json'),'utf8'));
  if(final.planes){
    const equal=await page.evaluate(async urls=>{
      const canvases=Array.from(document.querySelectorAll<HTMLCanvasElement>('figure canvas'));
      if(canvases.length!==urls.length)return false;
      for(const [i,canvas] of canvases.entries()){
        const img=new Image();
        img.src='data:image/png;base64,'+urls[i];
        await img.decode();
        const probe=document.createElement('canvas');
        probe.width=probe.height=200;
        const ctx=probe.getContext('2d')!;
        ctx.drawImage(img,0,0);
        const reference=ctx.getImageData(0,0,200,200).data;
        const actual=canvas.getContext('2d')!.getImageData(0,0,200,200).data;
        if(!actual.every((byte,j)=>byte===reference[j]))return false;
      }
      return true;
    },[final.seed,final.semantic,final.fused,final.gain] as string[]);
    expect(equal).toBeTruthy();
    console.log('Canvas RGBA matches four archived PNG maps');
  }
  expect(summary.device).toBe('cuda');
  expect(rows.length).toBeGreaterThan(0);
  expect(drift).toBeLessThan(clock.error+endClock.error+1);
  expect(ordered).toBeTruthy();
  if(process.env.DRONE_QA_STRICT==='1'){
    expect(continuous).toBeTruthy();
    expect(summary.frames).toBe(count);
    expect(summary.input_ticks).toBe(count);
    expect(result.missing).toBe(0);
    expect(result.late).toBe(0);
    expect(result.max+clock.error+drift).toBeLessThan(100);
    expect(Math.abs(result.fps-10)).toBeLessThan(.1);
  }
});
