'use client';

import { useEffect, useState } from 'react';
import { flushSync } from 'react-dom';
import { getJSON, getPackets, postJSON } from '../lib/api';
import type { ReviewInfo, User } from '../lib/types';
import styles from './UrbanLab.module.css';

type Packet = {active:true; scene:string; frame:number; age_ms:number; response_ms:number; pictures:string[]; published_ms:number; due_ms:number; due_monotonic_ms?:number; sequence:number};

function LiveReplay() {
  const [enabled,toggle] = useState(false);
  const [packet,set] = useState<Packet|null>(null);
  const [failed,fail] = useState(false);
  useEffect(()=>{
    if (!enabled) return;
    let stopped=false, timer:number, expiry:number;
    let after=0;
    async function renew() {
      try {await postJSON('/api/urban-lab/live')}
      catch {if (!stopped) fail(true)}
    }
    void renew();
    const renewal=window.setInterval(renew,4000);
    const controller=new AbortController();
    async function poll() {
      let delay=after ? 20 : 400;
      try {
        for await (const result of getPackets<Packet>('/api/urban-lab/live/stream?after='+after,controller.signal)) {
          if (stopped) return;
          const remaining=1500-Math.max(result.age_ms,Date.now()-result.published_ms);
          if (remaining<=0) continue;
          window.clearTimeout(expiry);
          fail(false);
          // Commit both small inline PNGs together. Synchronous decoding avoids
          // a second pair of offscreen images and a separate decode callback.
          flushSync(()=>set(result));
          expiry=window.setTimeout(()=>{after=0;set(null)},remaining);
          after=result.published_ms;
          delay=0;
        }
      } catch {
        if (!stopped) { set(null); fail(true); }
      }
      if (!stopped) timer=window.setTimeout(poll,delay);
    }
    void poll();
    return ()=>{stopped=true;controller.abort();window.clearInterval(renewal);window.clearTimeout(timer);window.clearTimeout(expiry)};
  },[enabled]);
  return <section>
    <div className={styles.row}><b>Lightweight GPU · Phát lại nuScenes · mục tiêu 10 Hz</b>
      <button onClick={()=>{set(null);fail(false);toggle(!enabled)}}>{enabled?'Ngắt theo dõi':'Theo dõi GPU'}</button></div>
    {enabled && (packet ? <>
      <p data-testid="live-frame" data-seq={packet.sequence} data-start={packet.due_ms} data-tick={packet.due_monotonic_ms}>{packet.scene} · Frame {packet.frame} · Xử lý và dựng ảnh {packet.response_ms} ms · Vàng là lớp động, xanh là lớp tĩnh</p>
      <div className={styles.controls}>{packet.pictures.map((src,i)=>
        <div key={i}><b>{i?'Dự báo sau 1,5 s':'BEV hiện tại'}</b><br/>
          <img decoding="sync" width="200" height="200" alt={i?'BEV dự báo GPU':'BEV GPU'} src={'data:image/png;base64,'+src}/></div>)}</div>
      <small>Luồng tạm thời, độc lập với bản gửi duyệt bên dưới.</small>
    </> : <p>{failed?'Mất kết nối API':'Đang chờ worker GPU phát frame mới.'}</p>)}
  </section>;
}

type Count = {tp:number; fp:number; fn:number; tn:number};
type Layer = {src:string; arrows:[number,number,number,number][]};
type WindowData = {
  scene:string; frame:number; token:string; score:number; tags:string[];
  tracks?:{id:number;category:string;global_xy_vxy:number[];predicted_only:boolean}[]|null;
  maps:Layer[]; preview:string; risk:string;
  exposure:{steps:{horizon_s:number; hits:number; alert_hits:number; retained_hits?:number; cells:number}[]};
};
type Report = {
  windows:WindowData[]; motion:{src:string; observed:boolean}[];
  variants:{name:string; iou:number; miou:number; epe:number; ade:number; fde:number}[];
  comparison:{name:string; clean:number; worst:number; scenario:string; latency:number|null}[];
  summary:{
    coverage:Record<string,number>; counts:Count|null; priority?:Count;
    shifted?:{counts:Count;priority_counts:Count}; ece:number[]|null;
    conservative?:{original:Count;shifted:Count};
    stream?:{frames:number; iou:number; miou:number; timing_ms:{total_ms:{median:number;p95:number}};
      schedule?:{hz:number;missed:number;response_ms:{p95:number}}};
  };
};
type Bundle = {fingerprint:string; report:Report; review:ReviewInfo};
const actions = {register:'Tạo bản nháp',note:'Ghi chú',revise:'Tạo phiên bản mới',submit:'Gửi duyệt',
  approved:'Duyệt phân tích',needs_changes:'Yêu cầu sửa',rejected:'Từ chối'};
type Action = keyof typeof actions;
const states: Record<string,string> = {unregistered:'Chưa đăng ký',draft:'Bản nháp',submitted:'Đang chờ duyệt',
  approved:'Đã duyệt phân tích',rejected:'Đã từ chối',needs_changes:'Cần sửa'};
const num = (value:number|null|undefined, digits=2) => value == null ? '—' : value.toFixed(digits);
const pct = (v:number|undefined) => v == null ? '—' : num(v*100)+'%';

function Prediction({layer,vectors}:{layer:Layer;vectors:boolean}) {
  return <div className={styles.canvas}>
    <img src={layer.src} alt="Occupancy theo thời gian"/>
    {vectors && <svg viewBox="0 0 200 200" role="img" aria-label="Vector vận tốc">
      <defs><marker id="tip" markerWidth="3" markerHeight="3" refX="2.6" refY="1.5" orient="auto">
        <path d="M0 0 L3 1.5 L0 3Z" fill="white"/></marker></defs>
      {layer.arrows.map(([x,y,u,v],i)=><line key={i} x1={x+.5} y1={y+.5} x2={x+.5+u} y2={y+.5+v}
        markerEnd="url(#tip)" stroke="white" strokeWidth=".55"/>)}
    </svg>}
  </div>;
}

export default function UrbanLab({user,onLogout}:{user:User;onLogout:()=>Promise<void>}) {
  const [data,setData] = useState<Bundle>();
  const [error,setError] = useState('');
  const [index,setIndex] = useState(0);
  const [h,setH] = useState(1);
  const [vectors,setVectors] = useState(true);
  const [frame,setFrame] = useState(0);
  const [comment,setComment] = useState('');
  const [busy,setBusy] = useState(false);
  useEffect(()=>{
    const abort = new AbortController();
    const id = new URLSearchParams(window.location.search).get('fingerprint');
    getJSON<Bundle>('/api/urban-lab'+(id?'?fingerprint='+encodeURIComponent(id):''),abort.signal)
      .then(value=>{
        setFrame(Math.max(0,value.report.motion.findIndex(m=>m.observed)));
        setData(value);
      }).catch(e=>{if (e.name!=='AbortError') setError(e.message);});
    return ()=>abort.abort();
  },[]);
  async function act(action:Action) {
    if (!data || busy || !comment.trim()) return;
    setBusy(true);setError('');
    try {
      const review = await postJSON<ReviewInfo>('/api/urban-lab/review',
        {action,comment,fingerprint:data.fingerprint,revision_id:data.review.revision_id});
      setData({...data,review});setComment('');
    } catch (e) { setError((e as Error).message); }
    finally { setBusy(false); }
  }
  const header=<header className={styles.row}>
    <nav><a href="/">RAV25</a>　/　<a href="/pipeline-v2">Pipeline v2</a>　/　Urban ADAS Lab</nav>
    <div className={styles.controls}>{user.username} · {user.role}<button onClick={onLogout}>Đăng xuất</button></div>
  </header>;
  if (!data) return <main className={styles.page}>{header}<h1>Urban ADAS Lab</h1>
    {error?<p role="alert">{error}</p>:<p>Đang nạp dữ liệu…</p>}</main>;
  const {report:r,review} = data;
  const {summary:s,windows} = r;
  const item = windows[index];
  const current = item.exposure.steps[h-1];
  const hardest = windows.reduce((best,w,i)=>w.score>windows[best].score?i:best,0);
  const stream = s.stream;
  return <main className={styles.page}>
    {header}
    {user.role==='engineer' && <LiveReplay/>}
    <div className={styles.row}><div><h1>Urban ADAS Lab</h1>
      <small>nuScenes mini · {windows.length} cửa sổ · Chỉ phân tích dữ liệu, không điều khiển xe</small></div>
      <a href="#review" className={styles.status}>{states[review.state]} ↓</a>
    </div>
    <div className={styles.stats}>
      <div>Coverage · mục tiêu ≥ 90%<b>{pct(s.coverage.empirical_coverage_overall)}</b></div>
      <div>ECE trước → sau<b>{s.ece?.map(n=>num(n,4)).join(' → ') ?? '—'}</b></div>
      <div>Dương giả gốc → ưu tiên<b>{s.counts?.fp ?? '—'} → {s.priority?.fp ?? '—'}</b></div>
      <div>{stream?'GPU nhẹ · p95 xử lý':'Flow hybrid · ADE'}<b>{stream?num(stream.timing_ms.total_ms.p95)+' ms':
        num(r.variants.find(v=>v.name==='hybrid')?.ade,3)+' m'}</b></div>
    </div>
    <div className={styles.row}>
      <div className={styles.controls}>
        <select aria-label="Cửa sổ dự báo" value={index} onChange={e=>setIndex(Number(e.target.value))}>
          {windows.map((w,i)=><option value={i} key={w.token}>{w.scene} · Frame {w.frame}</option>)}
        </select>
        <button onClick={()=>setIndex(hardest)}>Ca khó nhất</button>
      </div>
      <div className={styles.controls}>
        {['Hiện tại','+0,5 s','+1,0 s','+1,5 s'].map((text,i)=><button key={text} aria-pressed={h===i} onClick={()=>setH(i)}>{text}</button>)}
        <label><input type="checkbox" checked={vectors} onChange={e=>setVectors(e.target.checked)}/> Vận tốc</label>
      </div>
    </div>
    <div className={styles.maps} data-testid="maps" data-window={item.token+'-'+h}>
      <article><h2>Occupancy · {h?'+'+current.horizon_s+' s':'hiện tại'}</h2>
        <Prediction layer={item.maps[h]} vectors={vectors}/>
        <p><span style={{color:'#26cbb4'}}>● Động</span>　<span style={{color:'#ffae4d'}}>● Người và xe hai bánh</span>　● Tĩnh</p>
        <small>100 × 100 m · 0,5 m/ô · Mũi tên biểu diễn dịch chuyển 0,5 s.</small></article>
      <article><h2>Tia LiDAR · hiện tại</h2><img alt="Bằng chứng LiDAR" src={item.preview}/>
        <p>Ngọc · điểm chạm　Tím · khuất　Lam · tia đi qua</p><small>Vùng tối chưa có bằng chứng quan sát.</small></article>
      <article><h2>Rủi ro · hiện tại</h2><img alt="Bản đồ rủi ro" src={item.risk}/>
        <p>Vàng · hành lang　Đỏ · xung đột tia　Tím · khuất</p><small>Xám · bất định. Hành lang gộp cả ba mốc dự báo.</small></article>
    </div>
    <section>
      <div className={styles.row}><h2>Điểm ca khó · {num(item.score,3)}</h2>
        <strong aria-live="polite">{current ? (current.cells ? current.hits+' ô giao · '+
          (current.retained_hits===undefined?'':current.retained_hits+' ô giữ lại · ')+current.alert_hits+' ô ưu tiên':'Ngoài lưới'):'Mốc quan sát'}</strong>
      </div>
      <p>{item.tags.join(' · ')}</p><small>{item.token}</small>
      <p>Các ô chưa đủ bằng chứng vẫn được giữ để kiểm tra. Cảnh báo biểu thị giao vùng giả định, không phải xác suất va chạm.</p>
      {s.counts && !s.counts.tp && !s.counts.fn && <strong>Không có mẫu dương ở hành lang gốc để tính recall.</strong>}
      {item.tracks && <details><summary>CenterPoint tại mốc gốc · {item.tracks.length} đối tượng theo dõi · {item.tracks.filter(t=>t.predicted_only).length} chỉ dự báo</summary>
        {item.tracks.map(t=><p key={t.id}>#{t.id} · {t.category} · {Math.hypot(...t.global_xy_vxy.slice(2)).toFixed(1)} m/s · {t.predicted_only?'Chỉ dự báo':'Có quan sát'}</p>)}
      </details>}
      {s.conservative && s.shifted && <p>Lọc thận trọng · Dương giả gốc {s.counts?.fp} → {s.conservative.original.fp}
        {' · '}Dương giả dịch ngang {s.shifted.counts.fp} → {s.conservative.shifted.fp}
        {' · '}Bỏ sót dịch ngang {s.shifted.counts.fn} → {s.conservative.shifted.fn}</p>}
      {s.shifted && <p>Ưu tiên · Hành lang dịch ngang · Dương giả {s.shifted.counts.fp} → {s.shifted.priority_counts.fp}
        {' · '}Bỏ sót {s.shifted.counts.fn} → {s.shifted.priority_counts.fn}</p>}
    </section>
    <div className={styles.tables}>
      <section><h2>Dự báo 4D</h2><table><thead><tr>{['Nhánh','IoU %','mIoU %','EPE m/s','ADE m','FDE m'].map(x=><th key={x}>{x}</th>)}</tr></thead>
        <tbody>{r.variants.map(v=><tr key={v.name}><td>{v.name}</td><td>{num(v.iou)}</td><td>{num(v.miou)}</td>
          <td>{num(v.epe,3)}</td><td>{num(v.ade,3)}</td><td>{num(v.fde,3)}</td></tr>)}</tbody></table>
        <p>Coverage động {pct(s.coverage.empirical_coverage_dynamic)} · Vùng chiếm dụng {pct(s.coverage.empirical_coverage_geo_occupied)}</p>
      </section>
      {r.comparison.length>0 && <section><h2>So sánh cảm biến · mIoU</h2><table><thead><tr><th>Cấu hình</th><th>Sạch</th><th>Thấp nhất</th><th>Kịch bản</th></tr></thead>
        <tbody>{r.comparison.map(c=><tr key={c.name}><td>{c.name}</td><td>{num(c.clean)}%</td><td>{num(c.worst)}%</td><td>{c.scenario}</td></tr>)}</tbody></table>
        <small>Nhiễu mô phỏng. Ensemble cần kết quả của cả ba mạng.</small></section>}
    </div>
    {stream && <section><h2>GPU nhẹ · {stream.frames} frame</h2>
      <p>IoU {pct(stream.iou)} · mIoU {pct(stream.miou)} · Xử lý trung vị {num(stream.timing_ms.total_ms.median)} ms</p>
      {stream.schedule && <p>Phát lại gói cảm biến từ RAM ở {stream.schedule.hz} Hz · Trễ hạn {stream.schedule.missed}/{stream.frames} · p95 phản hồi {num(stream.schedule.response_ms.p95)} ms</p>}
      <small>{'forecast_ms' in stream.timing_ms
        ? 'Gồm giải mã, occupancy, flow radar và ba mốc dự báo. Kiểm chứng hình học và hiển thị chạy riêng.'
        : 'Chỉ đo occupancy tại mốc hiện tại. Dự báo 4D và kiểm chứng chạy riêng.'}</small></section>}
    {r.motion.length>0 && <section className={styles.clip}>
      <img alt="Chuyển động trong clip" src={r.motion[frame].src}/>
      <div><h2>Video offline · Frame {frame+1} / {r.motion.length}</h2>
        <p>{r.motion[frame].observed?'Vàng · sai khác ảnh sau bù chuyển động nền':'Thiếu điểm ghép tin cậy'}</p>
        <input type="range" aria-label="Frame video" min={0} max={r.motion.length-1} value={frame} onChange={e=>setFrame(Number(e.target.value))}/>
        <p>Trục thời gian độc lập. Độ sâu ước lượng từ clip không có đơn vị mét.</p></div></section>}
    <section id="review"><div className={styles.row}><h2>Kiểm duyệt · {states[review.state]}</h2>
      <a href={'/urban-lab?fingerprint='+data.fingerprint}>Bản lưu {data.fingerprint.slice(0,12)} ↗</a></div>
      <p>Quyết định áp dụng cho bản phân tích này. Không mở quyền xuất cho hệ thống điều khiển.</p>
      {review.manifest_matches===false && <p role="alert">Bản kê đã thay đổi. Cần kiểm tra lại phiên bản.</p>}
      {review.events.map(e=><p key={e.id}><b>{e.actor_username}</b> · {states[e.to_state]} · {e.comment}</p>)}
      <textarea aria-label="Nhận xét" maxLength={4000} value={comment} onChange={e=>setComment(e.target.value)} placeholder="Ghi nhận bằng chứng, cảnh cần xem lại hoặc lý do quyết định"/>
      <div className={styles.controls}>{(Object.keys(actions) as Action[]).filter(k=>
        review.permissions[['approved','needs_changes','rejected'].includes(k)?'decide':k]).map(k=>
        <button key={k} disabled={busy||!comment.trim()} onClick={()=>act(k)}>{actions[k]}</button>)}</div>
      {error&&<p role="alert">{error}</p>}
    </section>
  </main>;
}
