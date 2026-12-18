'use client';

import {useEffect, useState, useLayoutEffect, useRef} from 'react';
import {flushSync} from 'react-dom';
import {getJSON,postJSON,getPackets} from '../lib/api';
import type {User,ReviewInfo} from '../lib/types';
import styles from './DroneLab.module.css';

type Frame = {
  flicker?:number|null; tier_jsd?:number;
  oem_v4?:{
    matrix:{config:string;sensors:number;iou:number;miou:number;drop:number;latency:number;vram:number;pareto:boolean}[];
    crc:{seconds:number;threshold?:number;false_positive?:number}[];
    cases:{lab:string;case:string;delta_lidar?:number;delta_radar?:number;fn?:number;fp?:number;ade?:number;fde?:number}[];
    claims:{guard:string;observation:string;hypothesis:string}[];
  };
  planes?:string[];
  stream_id?:string;
  sequence:number; us:number; xyz:number[]; angles:number[]; ages:Record<string,number>;
  tier:number; simulated:boolean; seed:string; fused?:string; gain?:string; semantic?:string;
  forecast?:string[]; coverage_pct?:number|null; seed_ms:number; processing_ms?:number;
  lidar:number; radar:number; missing:string[];
  audit?:{us:number; confirmed:number; raw:number; flags:Record<string,number|null>;
    calibrated:boolean; uq?:{entropy:number;set_size:number};
    blind_exposure_reduction_pct:number|null; risk:{first_alert_s:number|null}};
};
type Data = {frame:Frame|null; age_ms?:number; fingerprint?:string; review?:ReviewInfo};
declare global {
  interface Window {
    droneRenderTrace?:number[][];
  }
}

// Expand the same palette indices as the archived PNG into a reusable buffer.
function makeSurface(ctx:CanvasRenderingContext2D){
  const image=ctx.createImageData(200,200);
  const colors=new Uint8ClampedArray(17*4);
  return {ctx,image,colors,palette:new Uint32Array(colors.buffer),pixels:new Uint32Array(image.data.buffer),
    bytes:new Uint8Array(80052),last:''};
}
function drawPlane(surface:ReturnType<typeof makeSurface>,encoded:string){
  const {ctx,image,colors,palette,pixels,bytes}=surface;
  if(encoded===surface.last&&encoded)return;
  if(encoded.length>106736)throw Error('Oversized map');
  const decoder=(bytes as Uint8Array & {setFromBase64?:(s:string)=>{written:number;read:number}}).setFromBase64;
  let length:number;
  if(decoder){
    const decoded=decoder.call(bytes,encoded);
    if(decoded.read!==encoded.length)throw Error('Incomplete base64');
    length=decoded.written;
  }else{
    const raw=atob(encoded);
    length=raw.length;
    for(let i=0;i<length;i++)bytes[i]=raw.charCodeAt(i);
  }
  const n=bytes[0];
  const start=1+3*n;
  if(!n||n>17||start>=length||(length-start)%2)throw Error('Invalid palette');
  for(let i=0;i<n;i++){
    for(let c=0;c<3;c++)colors[4*i+c]=bytes[1+3*i+c];
    colors[4*i+3]=255;
  }
  let offset=0;
  for(let i=start;i<length;i+=2){
    const end=offset+bytes[i]+1,index=bytes[i+1];
    if(index>=n||end>pixels.length)throw Error('Invalid run');
    const color=palette[index];
    if(end-offset<16){
      while(offset<end)pixels[offset++]=color;
    }else{
      pixels.fill(color,offset,end);
      offset=end;
    }
  }
  if(offset!==pixels.length)throw Error('Incomplete map');
  ctx.putImageData(image,0,0);
  surface.last=encoded;
}

function LivePlane({encoded,frame,name,src}:{encoded:string;frame:string;name:string;src:string}){
  const canvas=useRef<HTMLCanvasElement>(null);
  const surface=useRef<ReturnType<typeof makeSurface>|null>(null);
  const [fallback,setFallback]=useState(false);
  useEffect(()=>{
    const el=canvas.current;
    const onLoss=()=>setFallback(true);
    el?.addEventListener('contextlost',onLoss);
    return ()=>el?.removeEventListener('contextlost',onLoss);
  },[]);
  useLayoutEffect(()=>{
    const el=canvas.current;
    if(!el)return;
    try{
      if(!surface.current){
        // Every pixel is generated in CPU memory. Keep a CPU backing store
        // for putImageData rather than synchronizing four texture uploads.
        const ctx=el.getContext('2d',{alpha:false,willReadFrequently:true});
        if(!ctx){setFallback(true);return;}
        surface.current=makeSurface(ctx);
      }
      drawPlane(surface.current,encoded);
      el.dataset.drawn=frame;
    }catch{setFallback(true);}
  },[encoded,frame]);
  return fallback?<img alt={name} src={'data:image/png;base64,'+src} width="200" height="200"/>:
    <canvas ref={canvas} role="img" aria-label={name} width="200" height="200"/>;
}
const actions = {register:'Tạo hồ sơ',submit:'Gửi duyệt',approved:'Phê duyệt',needs_changes:'Yêu cầu sửa',
  rejected:'Từ chối',revise:'Tạo bản sửa',note:'Ghi chú'};

export default function DroneLab({user,onLogout}:{user:User;onLogout:()=>Promise<void>}) {
  const [data,set]=useState<Data>({frame:null});
  const [error,fail]=useState('');
  const [busy,wait]=useState(false);
  const [comment,write]=useState('');
  const [step,select]=useState(0);
  const [paused,pause]=useState(false);
  const mapsRef=useRef<HTMLElement>(null);
  useEffect(()=>{
    const id=new URLSearchParams(location.search).get('fingerprint');
    if (paused || (!id && user.role!=='engineer')) return;
    const ctl=new AbortController();
    let timer:number;
    let stale:number|undefined;
    let latest:Data;
    let staleAt=0;
    function expire(){
      stale=undefined;
      if(ctl.signal.aborted)return;
      const remaining=staleAt-performance.now();
      if(remaining>0)stale=window.setTimeout(expire,Math.ceil(remaining));
      else set({...latest,age_ms:1501});
    }
    let cursor='0';
    function update(next:Data){
      if(ctl.signal.aborted)return;
      set(next);fail('');
      if(!id){
        latest=next;
        staleAt=performance.now()+Math.max(0,1501-(next.age_ms??0));
        if(stale===undefined&&next.frame)stale=window.setTimeout(expire,Math.ceil(staleAt-performance.now()));
      }
    }
    async function poll(){
      try {
        if(id){
          update(await getJSON<Data>('/api/drone/snapshot?fingerprint='+encodeURIComponent(id),ctl.signal));
          return;
        }
        for await(const next of getPackets<Data & {cursor:string}>('/api/drone/live/stream?after='+cursor,ctl.signal)){
          cursor=next.cursor;
          // Do not let React batch consecutive packets from a single network
          // read into just the last map. Apply backpressure during catch-up.
          const trace=window.droneRenderTrace;
          const begin=trace?performance.now():0;
          flushSync(()=>update(next));
          if(trace&&next.frame&&trace.length<20000)trace.push([next.frame.sequence,begin,performance.now()]);
          if(next.frame){
            const maps=mapsRef.current?.getElementsByTagName('img');
            if(maps?.length)await Promise.allSettled(Array.from(maps,img=>img.decode()));
            if(!document.hidden&&!ctl.signal.aborted){
              await new Promise<void>(resolve=>{
                const fallback=window.setTimeout(resolve,60);
                requestAnimationFrame(()=>{
                  window.clearTimeout(fallback);
                  window.setTimeout(resolve,0);
                });
              });
            }
          }
        }
      } catch(e) {
        if(!ctl.signal.aborted){
          fail((e as Error).message);
          if(!id)timer=window.setTimeout(poll,500);
        }
        return;
      }
      if(!ctl.signal.aborted)timer=window.setTimeout(poll,0);
    }
    void poll();
    return ()=>{ctl.abort();window.clearTimeout(timer);window.clearTimeout(stale);};
  },[paused,user.role]);
  async function act(action?:string){
    wait(true);pause(true);fail('');
    try {
      const result=await postJSON<Data>(action?'/api/drone/review':'/api/drone/freeze',
        action?{action,comment,fingerprint:data.fingerprint,revision_id:data.review?.revision_id}:undefined);
      set(result);write('');
      history.replaceState(null,'','?fingerprint='+result.fingerprint);
    }catch(e){fail((e as Error).message);if(!action)pause(false);}
    finally{wait(false);}
  }
  const {frame:f,review:r}=data;
  const saved=!!data.fingerprint;
  const frameKey=f?[f.stream_id,f.sequence,f.us,f.tier].join('-'):'';
  const metrics=f?[
    ['Độ cao AGL',f.xyz[2].toFixed(1)+' m'],['Roll',f.angles[0].toFixed(1)+'°'],
    ['Pitch',f.angles[1].toFixed(1)+'°'],['Yaw',f.angles[2].toFixed(1)+'°'],
    ['Khởi tạo',f.seed_ms.toFixed(1)+' ms'],['Xử lý',f.processing_ms?.toFixed(1)+' ms']
  ]:[];
  return <main className={styles.lab}>
    <header><nav><a href="/">OCCFusion</a> / <a href="/pipeline-v2">Pipeline v2</a> / <a href="/urban-lab">Urban ADAS</a></nav>
      <button onClick={onLogout}>Đăng xuất</button></header>
    <h1>Drone · Bản đồ 4D</h1>
    <p>Chỉ phân tích và mô phỏng · Không điều khiển phương tiện · {user.username}</p>
    {error&&<p role="alert">{error}</p>}
    {!f&&!error&&<p>{user.role==='engineer'?'Chờ dữ liệu. Chạy bash tools/run_drone_v3.sh demo trong WSL.':'Mở liên kết SHA-256 do kỹ sư gửi để duyệt.'}</p>}
    {f&&<>
      <header><strong data-testid="drone-state" data-sequence={f.sequence}
        data-frame={frameKey}>{saved?'Bản lưu':(data.age_ms??0)>1500?'Khung cuối':'Đang nhận'} · {f.simulated?'Mô phỏng nuScenes':'Telemetry'} · #{f.sequence} · Tier {f.tier}</strong>
        {!saved?<button disabled={busy} onClick={()=>act()}>Lưu khung để duyệt</button>:user.role==='engineer'&&<a href="/drone-live">Trở lại trực tiếp</a>}
      </header>
      {!saved&&<small>Khi lưu, máy chủ lấy khung mới nhất. Hãy kiểm tra số khung trước khi gửi duyệt.</small>}
      <section className={styles.metrics}>{metrics.map(([name,value])=><div key={name}>{name}<b>{value}</b></div>)}</section>
      <p>LiDAR {f.lidar} điểm · Radar {f.radar} điểm · {Object.entries(f.ages).map(([name,age])=>name+' '+(age/1000).toFixed()+' ms').join(' · ')}</p>
      {!!f.missing.length&&<p role="status">Thiếu {f.missing.join(', ')}</p>}
      <label>Mốc dự báo <select value={step} onChange={e=>select(Number(e.target.value))}>
        {['Hiện tại','+0,5 s','+1,0 s','+1,5 s'].map((s,i)=><option key={s} value={i}>{s}</option>)}</select></label>
      <section className={styles.maps} ref={mapsRef} data-drone-maps>{[
        ['Tier 0 · Hình học',f.seed],['Tier 1 · Ngữ nghĩa',step?f.forecast?.[step-1]:f.semantic],
        ['Hợp nhất xe và drone',f.fused],['Vùng được quan sát thêm',f.coverage_pct==null?undefined:f.gain]
      ].map(([name,src],i)=>{
        const encoded=!saved&&!(i===1&&step)?f.planes?.[i]:undefined;
        return <figure key={name}><figcaption>{name}</figcaption>
          {src?(encoded?<LivePlane name={name!} encoded={encoded} src={src} frame={frameKey}/>:
            <img alt={name} src={'data:image/png;base64,'+src} width="200" height="200"/>):<p>Chưa có dữ liệu</p>}
        </figure>;
      })}</section>
      <p>Vàng là vùng có vật cản, xanh xám là vùng trống và nền tối là vùng chưa biết trên bản đồ hình học. Ngữ nghĩa hiển thị mã lớp lớn nhất theo cột.</p>
      <p>Voxel khuất được quan sát thêm {f.coverage_pct==null?'chưa có dữ liệu xe':f.coverage_pct.toFixed(2)+'%'}</p>
      {f.audit&&<section><h2>Kiểm chứng độc lập · {((f.us-f.audit.us)/1e6).toFixed(1)} s trước</h2>
        <p>{f.audit.confirmed}/{f.audit.raw} ô có bằng chứng · Giao cắt đầu tiên {f.audit.risk.first_alert_s==null?'chưa thấy':f.audit.risk.first_alert_s+' s'}</p>
        <p>{Object.entries(f.audit.flags).map(([k,v])=>k+' '+(v??'chưa đo')).join(' · ')}</p>
        <p>{f.audit.uq?'Số lớp trung bình trong tập dự đoán '+f.audit.uq.set_size.toFixed(2):'Chưa hiệu chuẩn độ bất định'}
          {' · '}Diện tích khuất được quan sát thêm trên đường giả định {f.audit.blind_exposure_reduction_pct==null?'chưa đo':f.audit.blind_exposure_reduction_pct.toFixed(1)+'%'}</p></section>}
      {f.tier_jsd!=null&&<p>3G · Số ô nhấp nháy {f.flicker??'chưa đủ lịch sử'} · JSD giữa các tầng {f.tier_jsd.toFixed(4)}</p>}
      {saved&&f.oem_v4&&<section data-testid="oem-v4">
        <h2>So sánh cấu hình OEM · Part-1</h2>
        <p>23 mẫu · C camera, L LiDAR, R radar. Chi phí đại diện theo số loại cảm biến. Mức giảm lớn nhất tính bằng điểm phần trăm mIoU.</p>
        <div style={{overflowX:'auto'}}><table><thead><tr>
          {['Cấu hình','Loại cảm biến','IoU %','mIoU %','Giảm','Trung vị ms','VRAM MB','Pareto'].map(k=><th key={k}>{k}</th>)}
        </tr></thead><tbody>{f.oem_v4.matrix.map(row=><tr key={row.config}>
          {[row.config,row.sensors,row.iou,row.miou,row.drop,row.latency,row.vram,row.pareto?'Có':'Không'].map((v,i)=><td key={i}>{v??'—'}</td>)}
        </tr>)}</tbody></table></div>
        <h3>Đối chiếu cảm biến và chuyển động</h3>
        {f.oem_v4.cases.map(c=><p key={c.lab+c.case}>{c.case} · {c.lab==='urban'?
          <>Bỏ sót {c.fn} · Báo giả {c.fp} · ADE {c.ade?.toFixed(3)} m · FDE {c.fde?.toFixed(3)} m</>:
          <>Δ mIoU khi thêm LiDAR {c.delta_lidar?.toFixed(2)} · Khi thêm radar {c.delta_radar?.toFixed(2)}</>}</p>)}
        <h3>Hiệu chuẩn rủi ro · Chỉ để đánh giá</h3>
        {f.oem_v4.crc.map(c=><p key={c.seconds}>{c.seconds} s · Ngưỡng {c.threshold??'chưa đủ mẫu'} · Tỷ lệ dương giả {c.false_positive==null?'—':(100*c.false_positive).toFixed(1)+'%'}</p>)}
        {f.oem_v4.claims.map((c,i)=><p key={i}>{c.guard} · {c.observation} · Giả thuyết chưa xác minh {c.hypothesis}</p>)}
      </section>}
      {r&&<section><h2>Hồ sơ · {r.state}</h2>
        <a data-testid="drone-review-link" href={'/drone-live?fingerprint='+data.fingerprint}>SHA-256 {data.fingerprint}</a>
        <textarea aria-label="Nhận xét" value={comment} onChange={e=>write(e.target.value)} maxLength={4000}/>
        {Object.entries(actions).map(([k,text])=>r.permissions[['approved','needs_changes','rejected'].includes(k)?'decide':k]&&
          <button key={k} disabled={busy||!comment.trim()} onClick={()=>act(k)}>{text}</button>)}</section>}
    </>}
  </main>;
}
