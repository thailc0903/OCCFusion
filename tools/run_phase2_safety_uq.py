"""Phase 2 CLI: 5-Check CPU Physics Guard + Calibrated Conformal UQ + 4D Risk Field.

Runs completely separated from raw AI inference:
  - Never modifies raw OCCFusion or Temporal-4D predictions.
  - Reuses VerifiedAssetLoader (SHA-256 verified NPZs) + build_window_causal_prior.
  - Fits Temperature Scaling (4A) and Hierarchical Split Conformal Prediction (4B, α-OCC)
    on a held-out calibration split and verifies finite-sample coverage on evaluation split.
  - Runs 5 deterministic CPU physics checks (3A-3E) and 4-layer risk analysis (5A-5D).
  - Analysis & simulation ONLY: never outputs vehicle control commands.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import evaluate_occupancy as occupancy
from tools.calibration.conformal_uq import (
    HierarchicalConformalCalibrator,
    compute_uncertainty_maps,
    fit_temperature_scaling,
)
from tools.forecasting.flow_gt import AnnotationFlowIndex, resolve_repo_path
from tools.forecasting.geometry import anchor_from_source
from tools.forecasting.kinematic_priors import (
    SavedDetectionVelocityIndex,
    materialize_horizon_priors,
)
from tools.risk.risk_field import (
    compute_occlusion_shadow_map,
    evaluate_counterfactual_trajectories,
    render_safety_risk_bev_png,
)
from tools.train_temporal_4d import VerifiedAssetLoader, load_causal_window_inputs
from tools.verification.physics_guard import run_all_physics_checks

NUSCENES_OCC_PALETTE = [
    [255, 255, 255], [255, 120, 50], [255, 192, 203], [255, 255, 0],
    [0, 150, 245], [0, 255, 255], [200, 180, 0], [255, 0, 0],
    [255, 240, 150], [135, 60, 0], [160, 32, 240], [255, 0, 255],
    [139, 137, 137], [75, 0, 75], [150, 240, 80], [230, 230, 250],
    [0, 175, 0],
]


def _quat_to_rot(q: list[float]) -> np.ndarray:
    w, x, y, z = [float(v) for v in q]
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def _se3(translation: list[float], rotation: list[float]) -> np.ndarray:
    m = np.eye(4, dtype=np.float64)
    m[:3, :3] = _quat_to_rot(rotation)
    m[:3, 3] = np.asarray(translation, dtype=np.float64)
    return m


def _load_nuscenes_sensor_tables(dataroot: Path, version: str = 'v1.0-mini') -> dict:
    vdir = dataroot / version
    out = {}
    for name in ('sample_data', 'calibrated_sensor', 'ego_pose', 'sensor'):
        rows = json.loads((vdir / f'{name}.json').read_text(encoding='utf-8'))
        out[name] = {r['token']: r for r in rows}
    sd_by_sample: dict[str, dict[str, dict]] = {}
    for sd in out['sample_data'].values():
        if sd.get('is_key_frame'):
            cs = out['calibrated_sensor'][sd['calibrated_sensor_token']]
            ch = out['sensor'][cs['sensor_token']]['channel']
            sd_by_sample.setdefault(sd['sample_token'], {})[ch] = sd
    out['_sd_by_sample'] = sd_by_sample
    return out


def _load_lidar_and_cams(
    tables: dict,
    sample_token: str,
    dataroot: Path,
    cam_names: tuple[str, ...] = ('CAM_FRONT', 'CAM_BACK'),
    img_scale: float = 0.25,
) -> tuple[np.ndarray | None, dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Load anchor LIDAR_TOP xyz + downscaled grayscale cams + exact lidar2img matrices."""
    chs = tables['_sd_by_sample'].get(sample_token, {})
    lidar_sd = chs.get('LIDAR_TOP')
    if lidar_sd is None:
        return None, {}, {}

    lidar_path = dataroot / lidar_sd['filename']
    lidar_pts = None
    if lidar_path.exists():
        raw = np.fromfile(str(lidar_path), dtype=np.float32)
        if raw.size % 5 == 0:
            lidar_pts = raw.reshape(-1, 5)[:, :3]

    cs_table = tables['calibrated_sensor']
    ep_table = tables['ego_pose']
    l_cs = cs_table[lidar_sd['calibrated_sensor_token']]
    l_ep = ep_table[lidar_sd['ego_pose_token']]
    t_lidar_to_global = _se3(l_ep['translation'], l_ep['rotation']) @ _se3(l_cs['translation'], l_cs['rotation'])

    cams_gray: dict[str, np.ndarray] = {}
    lidar2img: dict[str, np.ndarray] = {}
    try:
        from PIL import Image
    except Exception:
        Image = None

    for cname in cam_names:
        csd = chs.get(cname)
        if csd is None:
            continue
        c_cs = cs_table[csd['calibrated_sensor_token']]
        c_ep = ep_table[csd['ego_pose_token']]
        t_cam_to_global = _se3(c_ep['translation'], c_ep['rotation']) @ _se3(c_cs['translation'], c_cs['rotation'])
        t_lidar_to_cam = np.linalg.inv(t_cam_to_global) @ t_lidar_to_global

        k = np.eye(4, dtype=np.float64)
        k[:3, :3] = np.asarray(c_cs['camera_intrinsic'], dtype=np.float64)
        scale_m = np.diag([img_scale, img_scale, 1.0, 1.0])
        lidar2img[cname] = scale_m @ k @ t_lidar_to_cam

        img_path = dataroot / csd['filename']
        if Image is not None and img_path.exists():
            with Image.open(img_path) as im:
                im_g = im.convert('L')
                nw = max(32, int(round(im_g.width * img_scale)))
                nh = max(32, int(round(im_g.height * img_scale)))
                im_g = im_g.resize((nw, nh))
                cams_gray[cname] = np.asarray(im_g, dtype=np.float32)

    return lidar_pts, cams_gray, lidar2img


def _load_detection_boxes(det_index: SavedDetectionVelocityIndex, token: str) -> tuple[list[dict] | None, list[str] | None]:
    det_path = det_index.by_token.get(token)
    if det_path is None or not det_path.exists():
        return None, None
    doc = json.loads(det_path.read_bytes())
    return doc.get('boxes', []), doc.get('class_names', [])


def _load_anchor_gt(tables: dict, sample_token: str, gt_root: Path) -> np.ndarray | None:
    chs = tables['_sd_by_sample'].get(sample_token, {})
    lidar_sd = chs.get('LIDAR_TOP')
    if lidar_sd is None:
        return None
    gt_file = gt_root / f"{Path(lidar_sd['filename']).name}.npy"
    if not gt_file.exists():
        return None
    dense, _ = occupancy.sparse_to_dense(np.load(gt_file, allow_pickle=False))
    return dense


def _estimate_ego_velocity_xy(window: dict, flow_index: AnnotationFlowIndex) -> tuple[float, float]:
    hist = window['history']
    if len(hist) < 2:
        return 0.0, 0.0
    prev_f = hist[-2]
    anc_f = hist[-1]
    dt = max(1e-3, (float(anc_f['reference_timestamp_us']) - float(prev_f['reference_timestamp_us'])) * 1e-6)
    t_anc_from_prev = anchor_from_source(
        flow_index.global_from_lidar(anc_f['sample_token']),
        flow_index.global_from_lidar(prev_f['sample_token']),
    )
    dx = -float(t_anc_from_prev[0, 3])
    dy = -float(t_anc_from_prev[1, 3])
    return dx / dt, dy / dt


def anchor_frame_index(window: dict) -> int:
    """Use the scene frame of the anchor, never the filtered window ordinal."""
    anchor = window['history'][-1]
    if anchor['sample_token'] != window['anchor_token']:
        raise ValueError('Last history frame is not the anchor')
    return int(anchor['frame_index'])


def main() -> int:
    ap = argparse.ArgumentParser(description='Phase 2: Physics Guard + Conformal UQ + 4D Risk Field')
    ap.add_argument(
        '--val-manifest',
        default='work/forecasting/training_readiness_after_cache_v1/validation_manifest.json',
    )
    ap.add_argument('--dataroot', default='data/nuscenes')
    ap.add_argument('--gt-root', default='data/nuscenes/occ_samples/nuscenes_occ/samples')
    ap.add_argument('--det-dir', default='work_dirs/benchmark_detection_mini_val')
    ap.add_argument('--out-dir', default='work/forecasting/safety_uq_v1')
    ap.add_argument('--alpha', type=float, default=0.10, help='Conformal miscoverage target (0.10 => 90% coverage)')
    ap.add_argument('--max-windows', type=int, default=0, help='0 = all windows')
    args = ap.parse_args()

    out_dir = resolve_repo_path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'per_window').mkdir(parents=True, exist_ok=True)
    (out_dir / 'plots').mkdir(parents=True, exist_ok=True)

    manifest = json.loads(resolve_repo_path(args.val_manifest).read_text(encoding='utf-8'))
    windows = [w for w in manifest.get('windows', []) if w.get('status') == 'ready']
    if args.max_windows > 0:
        windows = windows[:args.max_windows]
    if not windows:
        raise RuntimeError('No ready validation windows found in manifest.')

    dataroot = resolve_repo_path(args.dataroot)
    gt_root = resolve_repo_path(args.gt_root)
    tables = _load_nuscenes_sensor_tables(dataroot, version='v1.0-mini')
    flow_index = AnnotationFlowIndex(data_root=dataroot, version='v1.0-mini')
    loader = VerifiedAssetLoader(flow_index, root=ROOT)
    det_index = SavedDetectionVelocityIndex(resolve_repo_path(args.det_dir))

    print(f'[Phase 2] Loaded {len(windows)} validation windows. Running calibration split...')
    cal_probs, cal_correct = [], []
    cal_pred_l, cal_pred_p, cal_gt_l = [], [], []
    cached_windows = []

    for idx, win in enumerate(windows):
        prior = load_causal_window_inputs(win, loader=loader, detection_index=det_index, root=ROOT)
        anc_lbl = prior.aligned_labels[2]
        anc_prb = prior.aligned_prob[2]
        gt_lbl = _load_anchor_gt(tables, win['anchor_token'], gt_root)

        cached_windows.append(dict(idx=idx, win=win, prior=prior, gt_lbl=gt_lbl))
        if gt_lbl is not None and (idx % 2 == 0):
            valid = gt_lbl != 255
            pl = anc_lbl[valid][::4]
            pp = anc_prb[valid][::4]
            gl = gt_lbl[valid][::4]
            cal_probs.append(pp)
            cal_correct.append((pl == gl).astype(np.float32))
            cal_pred_l.append(pl)
            cal_pred_p.append(pp)
            cal_gt_l.append(gl)

    if cal_probs:
        temp_res = fit_temperature_scaling(np.concatenate(cal_probs), np.concatenate(cal_correct), num_classes=17)
        fitted_t = float(temp_res['fitted_temperature'])
        conformal = HierarchicalConformalCalibrator(alpha=args.alpha, temperature=fitted_t)
        conf_fit = conformal.fit(
            np.concatenate(cal_pred_l),
            np.concatenate(cal_pred_p),
            np.concatenate(cal_gt_l),
        )
    else:
        fitted_t = 1.0
        temp_res = dict(fitted_temperature=1.0, note='no_anchor_gt_found_using_default_T1')
        conformal = HierarchicalConformalCalibrator(alpha=args.alpha, temperature=1.0)
        conf_fit = dict(alpha=args.alpha, note='default_quantiles_no_gt')

    print(f'[Phase 2] Fitted Temperature T={fitted_t:.4f} | Conformal quantiles={conf_fit.get("quantiles")}')

    per_window_summaries = []
    timings_ms = {'physics_guard': [], 'conformal_uq': [], 'risk_field': []}
    eval_cov_overall, eval_cov_dyn, eval_cov_geo = [], [], []
    top_plot_candidates = []

    for item in cached_windows:
        idx = item['idx']
        win = item['win']
        prior = item['prior']
        gt_lbl = item['gt_lbl']
        token = win['anchor_token']
        scene = win.get('scene') or win.get('scene_name') or 'unknown_scene'
        frame_idx = anchor_frame_index(win)

        anc_lbl = prior.aligned_labels[2]
        anc_prb = prior.aligned_prob[2]

        prior_logits, prior_flow_3d = materialize_horizon_priors(
            prior.aligned_labels, prior.aligned_prob, prior.aligned_valid, prior.fused_flow_bev
        )
        occ_horizons = prior_logits.argmax(axis=-1).astype(np.uint8)  # (3, 200, 200, 16)
        anchor_flow = prior_flow_3d[0]                                # (200, 200, 16, 3)

        lidar_pts, cams_gray, lidar2img = _load_lidar_and_cams(tables, token, dataroot)
        det_boxes, det_names = _load_detection_boxes(det_index, token)

        t0 = time.perf_counter()
        phys = run_all_physics_checks(
            occ_labels=anc_lbl,
            flow_mps=anchor_flow,
            lidar_points_xyz=lidar_pts,
            detection_boxes=det_boxes,
            detection_class_names=det_names,
            camera_images_gray=cams_gray,
            lidar2img_by_cam=lidar2img,
        )
        timings_ms['physics_guard'].append((time.perf_counter() - t0) * 1000.0)
        ray_mask = phys.pop('_ray_violation_bev_mask', None)

        t1 = time.perf_counter()
        conf_eval = conformal.predict_sets_and_verify(
            anc_lbl, anc_prb, gt_labels=(gt_lbl if (gt_lbl is not None and idx % 2 == 1) else None)
        )
        uq_maps = compute_uncertainty_maps(
            anc_lbl, anc_prb,
            warped_prev_labels=prior.aligned_labels[1],
            warped_prev_valid=prior.aligned_valid[1],
            temperature=fitted_t,
        )
        timings_ms['conformal_uq'].append((time.perf_counter() - t1) * 1000.0)

        conf_occ_mask = conf_eval.pop('_conformal_occupied_mask')
        conf_eval.pop('_conformal_dynamic_mask', None)
        conf_eval.pop('_set_size_grid', None)
        aleatoric_bev = uq_maps.pop('_aleatoric_bev')
        uq_maps.pop('_epistemic_bev', None)

        if idx % 2 == 1 and conf_eval.get('empirical_coverage_overall') is not None:
            eval_cov_overall.append(conf_eval['empirical_coverage_overall'])
            if conf_eval.get('empirical_coverage_dynamic') is not None:
                eval_cov_dyn.append(conf_eval['empirical_coverage_dynamic'])
            if conf_eval.get('empirical_coverage_geo_occupied') is not None:
                eval_cov_geo.append(conf_eval['empirical_coverage_geo_occupied'])

        t2 = time.perf_counter()
        shadow = compute_occlusion_shadow_map(anc_lbl)
        shadow_bev = shadow.pop('_shadow_risk_bev')
        ego_vxy = _estimate_ego_velocity_xy(win, flow_index)
        risk = evaluate_counterfactual_trajectories(
            occ_horizons=occ_horizons,
            ego_velocity_xy=ego_vxy,
            conformal_occ_mask_bev=conf_occ_mask.any(axis=2),
            shadow_risk_bev=shadow_bev,
        )
        timings_ms['risk_field'].append((time.perf_counter() - t2) * 1000.0)

        w_rec = dict(
            window_index=idx,
            split_role='calibration' if idx % 2 == 0 else 'evaluation',
            scene_name=scene,
            anchor_frame_index=frame_idx,
            anchor_sample_token=token,
            ego_velocity_xy_mps=[round(ego_vxy[0], 3), round(ego_vxy[1], 3)],
            physics_guard=phys,
            conformal_uq=conf_eval,
            uncertainty=uq_maps,
            occlusion_shadow=shadow,
            risk_field=risk,
        )
        per_window_summaries.append(w_rec)
        (out_dir / 'per_window' / f'{scene}_f{frame_idx:03d}.json').write_text(
            json.dumps(w_rec, indent=2), encoding='utf-8'
        )

        severity = float(phys['composite_physics_violation_score']) + float(risk['nominal_risk_score'])
        top_plot_candidates.append((severity, scene, frame_idx, anc_lbl, shadow_bev, aleatoric_bev, risk, ray_mask))

    top_plot_candidates.sort(key=lambda x: x[0], reverse=True)
    rendered_plots = []
    for rank, (_, scene, frame_idx, anc_lbl, shadow_bev, aleatoric_bev, risk, ray_mask) in enumerate(top_plot_candidates[:3], 1):
        p_out = out_dir / 'plots' / f'rank{rank}_{scene}_f{frame_idx:03d}_safety_dashboard.png'
        render_safety_risk_bev_png(
            p_out,
            occ_anchor=anc_lbl,
            palette=NUSCENES_OCC_PALETTE,
            shadow_risk_bev=shadow_bev,
            aleatoric_bev=aleatoric_bev,
            risk_report=risk,
            ray_violation_bev=ray_mask,
            title=f'Rank #{rank} {scene}/f{frame_idx:03d} | Risk={risk["nominal_risk_level"]} ({risk["nominal_risk_score"]:.2f})',
        )
        rendered_plots.append(str(p_out.relative_to(ROOT)))

    report = dict(
        schema_version='rav25_safety_uq_v1',
        analysis_only_no_vehicle_control=True,
        window_count=len(per_window_summaries),
        temperature_scaling=temp_res,
        conformal_calibration=conf_fit,
        heldout_eval_conformal_coverage=dict(
            target_coverage=round(1.0 - args.alpha, 4),
            mean_overall=round(float(np.mean(eval_cov_overall)), 5) if eval_cov_overall else None,
            mean_dynamic=round(float(np.mean(eval_cov_dyn)), 5) if eval_cov_dyn else None,
            mean_geo_occupied=round(float(np.mean(eval_cov_geo)), 5) if eval_cov_geo else None,
            eval_window_count=len(eval_cov_overall),
        ),
        latency_ms_median=dict(
            physics_guard=round(float(np.median(timings_ms['physics_guard'])), 2),
            conformal_uq=round(float(np.median(timings_ms['conformal_uq'])), 2),
            risk_field=round(float(np.median(timings_ms['risk_field'])), 2),
        ),
        summary_counts=dict(
            high_risk_windows=sum(1 for w in per_window_summaries if w['risk_field']['nominal_risk_level'] == 'HIGH_RISK'),
            caution_windows=sum(1 for w in per_window_summaries if w['risk_field']['nominal_risk_level'] == 'CAUTION'),
            extrinsic_drift_warnings=sum(1 for w in per_window_summaries if w['physics_guard']['alg_3e_extrinsic_drift'].get('drift_detected')),
            mean_ray_violation_rate=round(float(np.mean([w['physics_guard']['alg_3a_ray_casting'].get('violation_rate', 0.0) for w in per_window_summaries])), 6),
        ),
        rendered_plots=rendered_plots,
        windows=per_window_summaries,
    )

    rep_path = out_dir / 'safety_uq_report.json'
    rep_path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(f'[Phase 2] Done! Report saved to {rep_path}')
    print(json.dumps({
        'temperature': fitted_t,
        'heldout_eval_conformal_coverage': report['heldout_eval_conformal_coverage'],
        'latency_ms_median': report['latency_ms_median'],
        'summary_counts': report['summary_counts'],
    }, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
