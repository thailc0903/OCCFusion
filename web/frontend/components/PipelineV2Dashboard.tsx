'use client';

import { useEffect, useState } from 'react';
import { getJSON } from '../lib/api';
import type { User } from '../lib/types';

type TabKey = 'phase1' | 'phase2' | 'phase3' | 'phase4' | 'phase5';

interface PipelineV2Summary {
  analysis_only_no_vehicle_control?: boolean;
  phase1_temporal_4d_v2?: any;
  phase2_safety_uq?: any;
  phase3_fusion_robustness?: any;
  phase4_hard_cases?: any;
  phase4_regression_cards?: any[];
  phase5a_offline_video?: any;
  phase5b_online_fast_init?: any;
}

const fmt = (v: number | null | undefined, digits = 2, suffix = '') =>
  typeof v !== 'number' || !Number.isFinite(v) ? '—' : `${v.toFixed(digits)}${suffix}`;

export default function PipelineV2Dashboard({ user, onLogout }: { user: User; onLogout: () => Promise<void> }) {
  const [data, setData] = useState<PipelineV2Summary | null>(null);
  const [tab, setTab] = useState<TabKey>('phase1');
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    const controller = new AbortController();
    getJSON<PipelineV2Summary>('/api/pipeline-v2/summary', controller.signal)
      .then((res) => { setData(res); setLoading(false); })
      .catch((err) => { if (err.name !== 'AbortError') { setError(err.message); setLoading(false); } });
    return () => controller.abort();
  }, []);

  const p1 = data?.phase1_temporal_4d_v2;
  const p2 = data?.phase2_safety_uq;
  const p3 = data?.phase3_fusion_robustness;
  const p4 = data?.phase4_hard_cases;
  const p5a = data?.phase5a_offline_video;
  const p5b = data?.phase5b_online_fast_init;
  const warmPeaks = (p5b?.frames ?? []).filter((frame: any) => frame.role === 'warm_cached_csr')
    .map((frame: any) => frame.peak_vram_mb).filter(Number.isFinite);
  const stageTimes = ['physics_guard', 'conformal_uq', 'risk_field'].map(k => p2?.latency_ms_median?.[k]);

  const p1Rows = p1?.tiers
    ? Object.entries(p1.tiers).map(([tier, vals]: [string, any]) => ({
        tier,
        iou: vals?.mean_occupancy_iou != null ? vals.mean_occupancy_iou * 100 : vals?.mean_occupancy_iou_pct,
        miou: vals?.mean_semantic_miou != null ? vals.mean_semantic_miou * 100 : vals?.mean_semantic_miou_pct,
        epe: vals?.flow_metrics?.dynamic_epe_mps ?? vals?.dynamic_epe_mps,
        ade: vals?.flow_metrics?.ADE_m ?? vals?.ADE_m,
        fde: vals?.flow_metrics?.FDE_m ?? vals?.FDE_m,
        movAde: vals?.flow_metrics?.moving_ADE_m ?? vals?.moving_ADE_m,
        movFde: vals?.flow_metrics?.moving_FDE_m ?? vals?.moving_FDE_m,
      }))
    : (p1?.summary_table ?? p1?.summary ?? []).map((r: any) => ({
        tier: r.tier,
        iou: r.mean_occupancy_iou_pct,
        miou: r.mean_semantic_miou_pct,
        epe: r.dynamic_epe_mps,
        ade: r.ADE_m,
        fde: r.FDE_m,
        movAde: r.moving_ADE_m,
        movFde: r.moving_FDE_m,
      }));

  return (
    <div className="app-shell">
      <header className="topbar">
        <a className="brand" href="/">
          <span><strong>RAV25</strong><span className="brand-sub">OCCUPANCY LAB</span></span>
        </a>
        <div className="topbar-divider" />
        <div className="breadcrumb">Workspace <span>/</span> <b>Pipeline v2 Lab (4D · Safety · VLM)</b></div>
        <span className="local-badge"><i /> ANALYSIS ONLY · NO VEHICLE CONTROL</span>
        <div className="account-menu">
          <span><b>{user.username}</b><small>{user.role === 'engineer' ? 'Engineer' : 'Reviewer'}</small></span>
          <button onClick={onLogout}>Đăng xuất</button>
        </div>
      </header>

      <div className="workspace">
        <aside className="sidebar">
          <div className="workspace-label">ĐIỀU HƯỚNG</div>
          <a className="benchmark-link" href="/">← Occupancy explorer</a>
          <a className="benchmark-link" href="/urban-lab">Urban ADAS Lab ↗</a>
          <a className="benchmark-link" href="/drone-live">Pipeline v3 · Drone 6-DoF ↗</a>
          <a className="benchmark-link" href="/benchmarks">Benchmark mini_val ↗</a>
          <a className="benchmark-link" href="/detections">CenterPoint detection ↗</a>
          <div className="workspace-label" style={{ marginTop: 18 }}>PIPELINE V2 (5 GIAI ĐOẠN)</div>
          {(
            [
              ['phase1', '01 · 4D Occ & Flow'],
              ['phase2', '02 · Physics · UQ · Risk'],
              ['phase3', '03 · Fusion & Weather'],
              ['phase4', '04 · Hard-Case & VLM'],
              ['phase5', '05 · Offline & Online'],
            ] as [TabKey, string][]
          ).map(([key, label]) => (
            <button
              key={key}
              className={tab === key ? 'primary-button' : 'benchmark-link'}
              style={{ width: '100%', textAlign: 'left', marginBottom: 6, cursor: 'pointer' }}
              onClick={() => setTab(key)}
            >
              {label}
            </button>
          ))}
        </aside>

        <main style={{ flex: 1, padding: '20px 24px', overflowY: 'auto' }}>
          {loading && <div className="card">Đang tải dữ liệu thực nghiệm Pipeline v2…</div>}
          {error && <div className="card auth-error" role="alert">Lỗi tải dữ liệu: {error}</div>}

          {!loading && !error && tab === 'phase1' && (
            <section className="card">
              <div className="card-title">
                <h2>Giai đoạn 1 (v2) — 4D Temporal Occupancy & Multi-Source Flow</h2>
                {p1?.splits && <span className="micro-tag">{p1.splits.val_windows} MINI_VAL WINDOWS</span>}
              </div>
              {!p1 ? (
                <p>Chưa có báo cáo <code>work/forecasting/temporal_4d_v2/temporal_4d_report.json</code>.</p>
              ) : (
                <>
                  <div className="timing-grid" style={{ marginBottom: 16 }}>
                    <div className="time-stat">
                      <span>4D Head Median Latency</span>
                      <strong>{fmt(p1.telemetry?.neural_head_forward_latency?.median_ms ?? p1.head_latency_ms?.median_ms, 1, ' ms')}</strong>
                      <small>{p1.telemetry?.gpu_name ?? '—'} · ConvGRU + Gaussians</small>
                    </div>
                    <div className="time-stat">
                      <span>Train / Val Split</span>
                      <strong>{p1.splits?.train_windows ?? '—'} / {p1.splits?.val_windows ?? '—'}</strong>
                      {p1.splits?.train_val_disjoint && <small>Scene-disjoint</small>}
                    </div>
                  </div>
                  <div style={{ overflowX: 'auto' }}>
                    <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: 13 }}>
                      <thead>
                        <tr style={{ borderBottom: '1px solid rgba(255,255,255,0.15)', textAlign: 'left' }}>
                          <th style={{ padding: '8px 6px' }}>Tier / Mô hình</th>
                          <th style={{ padding: '8px 6px' }}>Mean IoU (%)</th>
                          <th style={{ padding: '8px 6px' }}>Mean mIoU (%)</th>
                          <th style={{ padding: '8px 6px' }}>Dyn EPE (m/s)</th>
                          <th style={{ padding: '8px 6px' }}>ADE / FDE (m)</th>
                          <th style={{ padding: '8px 6px' }}>Moving ADE / FDE (m)</th>
                        </tr>
                      </thead>
                      <tbody>
                        {p1Rows.map((r: any) => (
                          <tr key={r.tier} style={{ borderBottom: '1px solid rgba(255,255,255,0.08)' }}>
                            <td style={{ padding: '8px 6px', fontWeight: 600 }}>{r.tier}</td>
                            <td style={{ padding: '8px 6px' }}>{fmt(r.iou, 2, '%')}</td>
                            <td style={{ padding: '8px 6px' }}>{fmt(r.miou, 2, '%')}</td>
                            <td style={{ padding: '8px 6px' }}>{fmt(r.epe, 3)}</td>
                            <td style={{ padding: '8px 6px' }}>{fmt(r.ade, 3)} / {fmt(r.fde, 3)}</td>
                            <td style={{ padding: '8px 6px' }}>{fmt(r.movAde, 3)} / {fmt(r.movFde, 3)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </>
              )}
            </section>
          )}

          {!loading && !error && tab === 'phase2' && (
            <section className="card">
              <div className="card-title">
                <h2>Giai đoạn 2 — 5-Check CPU Physics Guard · Conformal UQ (α-OCC) · 4D Risk</h2>
                <span className="micro-tag">100% CPU · SEPARATED FROM AI</span>
              </div>
              {!p2 ? (
                <p>Chưa có báo cáo <code>work/forecasting/safety_uq_v1/safety_uq_report.json</code>.</p>
              ) : (
                <>
                  <div className="timing-grid" style={{ marginBottom: 16 }}>
                    <div className="time-stat">
                      <span>Temperature Scaling (T)</span>
                      <strong>{fmt(p2.temperature_scaling?.fitted_temperature, 2)}</strong>
                      <small>ECE: {fmt(p2.temperature_scaling?.before?.ece, 4)} → {fmt(p2.temperature_scaling?.after?.ece, 4)}</small>
                    </div>
                    <div className="time-stat">
                      <span>Conformal Coverage (Dynamic)</span>
                      <strong>{fmt(p2.heldout_eval_conformal_coverage?.mean_dynamic == null ? null : p2.heldout_eval_conformal_coverage.mean_dynamic * 100, 2, '%')}</strong>
                      <small>Target ≥ {fmt((p2.heldout_eval_conformal_coverage?.target_coverage ?? 0.9) * 100, 0, '%')}</small>
                    </div>
                    <div className="time-stat">
                      <span>Tổng trung vị thời gian CPU từng bước</span>
                      <strong>{fmt(stageTimes.every(Number.isFinite) ? stageTimes.reduce((a, b) => a + b) : null, 1, ' ms')}</strong>
                      <small>Guard {fmt(p2.latency_ms_median?.physics_guard, 1)} · UQ {fmt(p2.latency_ms_median?.conformal_uq, 1)} · Risk {fmt(p2.latency_ms_median?.risk_field, 1)}</small>
                    </div>
                    <div className="time-stat">
                      <span>HIGH_RISK Windows</span>
                      <strong>{p2.summary_counts?.high_risk_windows ?? '—'} / {p2.window_count ?? '—'}</strong>
                      <small>Ray ghost rate: {fmt(p2.summary_counts?.mean_ray_violation_rate * 100, 2, '%')}</small>
                    </div>
                  </div>
                  <h3>Top-3 Safety & Uncertainty BEV Dashboards</h3>
                  <div style={{ display: 'grid', gridTemplateColumns: '1fr', gap: 14, marginTop: 10 }}>
                    {(p2.plots ?? []).map((pl: any) => (
                      <figure key={pl.filename} style={{ margin: 0 }}>
                        <img
                          src={pl.url}
                          alt={pl.filename}
                          style={{ width: '100%', borderRadius: 8, border: '1px solid rgba(255,255,255,0.12)' }}
                        />
                        <figcaption style={{ fontSize: 12, opacity: 0.75, marginTop: 4 }}>{pl.filename}</figcaption>
                      </figure>
                    ))}
                  </div>
                </>
              )}
            </section>
          )}

          {!loading && !error && tab === 'phase3' && (
            <section className="card">
              <div className="card-title">
                <h2>Giai đoạn 3 — So sánh 3 cấu hình Fusion (C+R / C+L / C+L+R) & Stress-Test Thời tiết</h2>
                <span className="micro-tag">SIMULATED CORRUPTION TAGGED</span>
              </div>
              {!p3 ? (
                <p>Chưa có báo cáo <code>work/stress_test/fusion_robustness_v1/robustness_report.json</code>.</p>
              ) : (
                <div style={{ overflowX: 'auto' }}>
                  <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: 13 }}>
                    <thead>
                      <tr style={{ borderBottom: '1px solid rgba(255,255,255,0.15)', textAlign: 'left' }}>
                        <th style={{ padding: '8px 6px' }}>Config</th>
                        <th style={{ padding: '8px 6px' }}>Scenario</th>
                        <th style={{ padding: '8px 6px' }}>Input Mode</th>
                        <th style={{ padding: '8px 6px' }}>IoU (%)</th>
                        <th style={{ padding: '8px 6px' }}>mIoU (%)</th>
                        <th style={{ padding: '8px 6px' }}>Median Latency (ms)</th>
                      </tr>
                    </thead>
                    <tbody>
                      {(p3.results ?? []).map((r: any, i: number) => (
                        <tr key={`${r.config}-${r.scenario}-${i}`} style={{ borderBottom: '1px solid rgba(255,255,255,0.08)' }}>
                          <td style={{ padding: '7px 6px', fontWeight: r.config === 'ADAPTIVE_ENSEMBLE' ? 700 : 500 }}>{r.config}</td>
                          <td style={{ padding: '7px 6px' }}>{r.scenario}</td>
                          <td style={{ padding: '7px 6px', opacity: 0.8 }}>{r.input_mode}</td>
                          <td style={{ padding: '7px 6px' }}>{fmt(r.iou_pct, 2, '%')}</td>
                          <td style={{ padding: '7px 6px' }}>{fmt(r.miou_pct, 2, '%')}</td>
                          <td style={{ padding: '7px 6px' }}>{fmt(r.median_latency_ms, 0, ' ms')}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </section>
          )}

          {!loading && !error && tab === 'phase4' && (
            <section className="card">
              <div className="card-title">
                <h2>Giai đoạn 4 — Top-5 Corner Cases & OpenAI GPT Vision Root-Cause Diagnosis</h2>
                <span className="micro-tag">{p4?.vlm_model || 'DETERMINISTIC'} · PENDING ENGINEER REVIEW</span>
              </div>
              {!p4 ? (
                <p>Chưa có báo cáo <code>work/mining/hard_cases_v1/hard_cases_report.json</code>.</p>
              ) : (
                <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
                  {(p4.top_hard_cases ?? []).map((c: any, idx: number) => (
                    <div key={`${c.scene_name}-${c.anchor_frame_index}`} style={{ padding: 14, borderRadius: 8, border: '1px solid rgba(255,255,255,0.12)' }}>
                      <div style={{ display: 'flex', justifyContent: 'space-between', flexWrap: 'wrap', gap: 8 }}>
                        <strong>#{idx + 1} · {c.scene_name} / frame {c.anchor_frame_index}</strong>
                        <span className="micro-tag">Score: {fmt(c.hard_case_scoring?.total_hard_case_score, 3)} · {c.vlm_assistant?.review_status}</span>
                      </div>
                      <div style={{ fontSize: 12, opacity: 0.85, margin: '6px 0 10px' }}>
                        Tags: {(c.hard_case_scoring?.odd_taxonomy_tags ?? []).join(' · ')}
                      </div>
                      {c.montage_url && (
                        <img
                          src={c.montage_url}
                          alt={`Montage ${c.scene_name}`}
                          style={{ width: '100%', maxWidth: 820, borderRadius: 6, marginBottom: 10 }}
                        />
                      )}
                      {c.vlm_assistant?.diagnosis && (
                        <div style={{ fontSize: 13, lineHeight: 1.5 }}>
                          <p><b>Root Cause ({c.vlm_assistant.model}):</b> {c.vlm_assistant.diagnosis.root_cause_hypothesis}</p>
                          <p><b>Primary Failure Mode:</b> {c.vlm_assistant.diagnosis.primary_sensor_failure_mode}</p>
                          <p><b>Recommended Stress Test:</b> {c.vlm_assistant.diagnosis.recommended_stress_test_scenario}</p>
                        </div>
                      )}
                    </div>
                  ))}
                </div>
              )}
            </section>
          )}

          {!loading && !error && tab === 'phase5' && (
            <section className="card">
              <div className="card-title">
                <h2>Giai đoạn 5 — Offline Video 4D Reconstructor & Online Fast-Init Cached-CSR</h2>
                <span className="micro-tag">OFFLINE · ONLINE</span>
              </div>
              {!p5a && !p5b ? <p>Chưa có báo cáo giai đoạn 5.</p> : (
              <div className="timing-grid" style={{ marginBottom: 16 }}>
                <div className="time-stat">
                  <span>Phase 5A · Offline Video 4D</span>
                  <strong>{fmt(p5a?.elapsed_seconds, 3, ' s')}</strong>
                  <small>{p5a?.frames_processed ?? '—'} frames · {p5a?.static_voxels ?? '—'} static voxels · {p5a?.dynamic_gaussian_states ?? '—'} Gaussians</small>
                </div>
                <div className="time-stat">
                  <span>Phase 5B · Cold CSR Build</span>
                  <strong>{fmt(p5b?.cold_frame_forward_ms, 0, ' ms')}</strong>
                  <small>Frame đầu tạo CSR cache 1 lần</small>
                </div>
                <div className="time-stat">
                  <span>Phase 5B · Warm Cached-CSR{p5b?.fp16 ? ' + FP16' : ''}</span>
                  <strong>{fmt(p5b?.warm_median_forward_ms, 0, ' ms')}</strong>
                  <small>Speedup {fmt(p5b?.csr_cache_speedup_x, 2, 'x')} vs cold</small>
                </div>
                <div className="time-stat">
                  <span>Đỉnh bộ nhớ PyTorch khi đã có cache</span>
                  <strong>{fmt(warmPeaks.length ? Math.max(...warmPeaks) : null, 0, ' MiB')}</strong>
                  <small>{warmPeaks.length} frame có số đo</small>
                </div>
              </div>
              )}
            </section>
          )}
        </main>
      </div>
    </div>
  );
}
