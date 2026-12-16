"""Phase 3 CLI: 3-Config Sensor Fusion Comparison (C+R vs C+L vs C+L+R)
+ Multi-Sensor Adverse Weather / Calibration Drift Stress-Test
+ Spatial Sensor-Health Log-Odds Adaptive Ensemble (Alg 1D).

Runs 1 config at a time on GPU to stay strictly within 4GB VRAM.
Never mutates raw nuScenes files on disk; all corruptions are in-RAM and tagged
with input_mode='simulated_corruption'.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import evaluate_occupancy as occupancy
from tools.corruption.adverse_weather import (
    SUPPORTED_SCENARIOS,
    apply_synchronized_corruption,
    spatial_sensor_health_ensemble,
)
from tools.forecasting.flow_gt import resolve_repo_path


CONFIG_SPECS = {
    'CR': 'configs/OccFusion_CR_infer_mini.py',
    'CL': 'configs/OccFusion_CL_infer_mini.py',
    'CLR': 'configs/OccFusion_infer_mini.py',
}

# Deterministic sensor-health weights per scenario proxy (can also be driven by Alg 3A/3E).
SCENARIO_HEALTH_WEIGHTS = {
    'clean': {'CLR': 1.0, 'CL': 0.85, 'CR': 0.70},
    'rain_s1': {'CLR': 1.0, 'CL': 0.80, 'CR': 0.90},
    'rain_s2': {'CLR': 0.95, 'CL': 0.65, 'CR': 1.05},
    'rain_s3': {'CLR': 0.85, 'CL': 0.45, 'CR': 1.25},
    'fog_s2': {'CLR': 0.90, 'CL': 0.55, 'CR': 1.15},
    'low_light_s2': {'CLR': 1.0, 'CL': 0.95, 'CR': 0.75},
    'cam_front_drop': {'CLR': 1.0, 'CL': 0.95, 'CR': 0.65},
    'lidar_drop_50pct': {'CLR': 0.90, 'CL': 0.45, 'CR': 1.25},
    'extrinsic_drift_2deg': {'CLR': 0.95, 'CL': 0.85, 'CR': 0.85},
}


def _select_eval_frames(nusc, num_frames: int) -> list[tuple[str, int, str, Path]]:
    """Pick evenly spaced mini_val frames (scene-0103 + scene-0916) that have GT."""
    gt_root = resolve_repo_path('data/nuscenes/occ_samples/nuscenes_occ/samples')
    candidates = []
    for sname in ('scene-0103', 'scene-0916'):
        matches = [i for i, s in enumerate(nusc.scene) if s['name'] == sname]
        if not matches:
            continue
        scene = nusc.scene[matches[0]]
        tok = scene['first_sample_token']
        f_idx = 0
        scene_frames = []
        while tok:
            sample = nusc.get('sample', tok)
            lidar_sd = nusc.get('sample_data', sample['data']['LIDAR_TOP'])
            gt_path = gt_root / f"{Path(lidar_sd['filename']).name}.npy"
            if gt_path.exists():
                scene_frames.append((sname, f_idx, tok, gt_path))
            tok = sample['next']
            f_idx += 1
        if scene_frames:
            per_scene = max(1, (num_frames + 1) // 2)
            idxs = np.linspace(3, max(3, len(scene_frames) - 4), per_scene, dtype=int)
            for idx in sorted(set(int(i) for i in idxs)):
                candidates.append(scene_frames[min(idx, len(scene_frames) - 1)])
    return candidates[:num_frames]


def _prepare_corrupted_frame(nusc, scene_name: str, frame_index: int, cfg, model, scenario: str, seed: int):
    import torch
    from mmengine.dataset import Compose, pseudo_collate
    from tools import infer_nuscenes_mini as infer

    warnings = []
    scene_idx = infer.resolve_scene_index(nusc, scene_name=scene_name)
    scene, sample = infer.select_sample(nusc, scene_idx, frame_index)
    results, lidar_sweeps, _ = infer.make_frame_info(nusc, sample, cfg, warnings)
    results, _ = infer.load_points(results, lidar_sweeps, cfg, warnings)

    transforms = Compose(cfg.inference_pipeline)
    for tr in transforms.transforms[:-1]:
        results = tr(results)

    # Apply synchronized physical corruption in-RAM
    orig_pts = results['points']
    orig_rad = results['radars']
    raw_pts = orig_pts.tensor.cpu().numpy()
    raw_rad = (
        orig_rad.tensor.cpu().numpy()
        if hasattr(orig_rad, 'tensor')
        else (orig_rad.cpu().numpy() if hasattr(orig_rad, 'cpu') else np.asarray(orig_rad, dtype=np.float32))
    )
    c_imgs, c_lidar, c_radar, c_l2i, prov = apply_synchronized_corruption(
        imgs_bgr=results['img'],
        lidar_points=raw_pts,
        radar_points=raw_rad,
        lidar2img=results['lidar2img'],
        scenario=scenario,
        seed=seed,
    )
    results['img'] = c_imgs
    results['points'] = type(orig_pts)(
        torch.from_numpy(c_lidar),
        points_dim=c_lidar.shape[1],
        attribute_dims=orig_pts.attribute_dims,
    )
    if hasattr(orig_rad, 'tensor'):
        results['radars'] = type(orig_rad)(
            torch.from_numpy(c_radar),
            points_dim=c_radar.shape[1],
            attribute_dims=orig_rad.attribute_dims,
        )
    else:
        results['radars'] = torch.from_numpy(c_radar)
    results['lidar2img'] = c_l2i

    packed = transforms.transforms[-1](results)
    with torch.inference_mode():
        prepared = model.data_preprocessor(pseudo_collate([packed]), training=False)
    return prepared, prov


def main() -> int:
    ap = argparse.ArgumentParser(description='Phase 3: 3-Config Fusion & Adverse Weather Stress-Test')
    ap.add_argument('--configs', default='CR,CL,CLR', help='Comma-separated subset of CR,CL,CLR')
    ap.add_argument(
        '--scenarios',
        default='clean,rain_s2,rain_s3,fog_s2,cam_front_drop,extrinsic_drift_2deg',
        help=f'Comma-separated subset of {",".join(SUPPORTED_SCENARIOS)}',
    )
    ap.add_argument('--frames', type=int, default=4, help='Number of mini_val frames to evaluate')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--out-dir', default='work/stress_test/fusion_robustness_v1')
    args = ap.parse_args()

    import torch
    from mmengine.config import Config
    from mmdet3d.registry import MODELS
    from mmdet3d.utils import register_all_modules
    from nuscenes.nuscenes import NuScenes
    from tools import infer_nuscenes_mini as infer

    register_all_modules(init_default_scope=True)
    out_dir = resolve_repo_path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg_names = [c.strip().upper() for c in args.configs.split(',') if c.strip()]
    scenarios = [s.strip() for s in args.scenarios.split(',') if s.strip()]
    for s in scenarios:
        if s not in SUPPORTED_SCENARIOS:
            raise ValueError(f'Unknown scenario: {s}')

    nusc = NuScenes(version='v1.0-mini', dataroot=str(resolve_repo_path('data/nuscenes')), verbose=False)
    eval_frames = _select_eval_frames(nusc, args.frames)
    print(f'[Phase 3] Selected {len(eval_frames)} mini_val frames x {len(scenarios)} scenarios x {len(cfg_names)} configs.')

    gt_by_token = {
        tok: occupancy.sparse_to_dense(np.load(gt_p, allow_pickle=False))[0]
        for _, _, tok, gt_p in eval_frames
    }
    # Store compact (labels uint8, max_prob float16) in RAM for Adaptive Ensemble across configs.
    saved_preds: dict[tuple[str, str], dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    metrics_rows = []

    for cfg_name in cfg_names:
        cfg_path = resolve_repo_path(CONFIG_SPECS[cfg_name])
        cfg = Config.fromfile(str(cfg_path))
        ckpt_path = resolve_repo_path(cfg.load_from)
        if not ckpt_path.exists():
            print(f'[Phase 3] WARNING: Skipping {cfg_name} because checkpoint {ckpt_path} is missing.')
            continue

        print(f'\n[Phase 3] === Loading {cfg_name} ({ckpt_path.name}) ===')
        model = MODELS.build(cfg.model)
        dummy_rep = {}
        infer.strict_load_checkpoint(model, ckpt_path, dummy_rep)
        model.to(args.device)
        model.eval()
        model.data_preprocessor.cpu()

        for sc_name in scenarios:
            conf_mat = np.zeros((17, 17), dtype=np.int64)
            latencies_ms = []
            peak_vram_mb = 0.0
            prov_sample = None

            for f_i, (sname, f_idx, tok, _) in enumerate(eval_frames):
                prepared, prov = _prepare_corrupted_frame(
                    nusc, sname, f_idx, cfg, model, sc_name, seed=args.seed + f_i * 17
                )
                prov_sample = prov
                batch = infer.move_data(prepared, args.device)
                if args.device.startswith('cuda'):
                    torch.cuda.reset_peak_memory_stats(args.device)
                    torch.cuda.synchronize(args.device)
                t0 = time.perf_counter()
                with torch.inference_mode():
                    logits = model(inputs=batch['inputs'], data_samples=batch['data_samples'], mode='tensor')
                    logits_cpu = logits[0].detach().float().cpu()
                    max_p, pred_l = logits_cpu.softmax(dim=-1).max(dim=-1)
                    pred_np = pred_l.numpy().astype(np.uint8)
                    prob_np = max_p.numpy().astype(np.float16)
                if args.device.startswith('cuda'):
                    torch.cuda.synchronize(args.device)
                    peak_vram_mb = max(peak_vram_mb, torch.cuda.max_memory_allocated(args.device) / (1024 ** 2))
                dt_ms = (time.perf_counter() - t0) * 1000.0
                latencies_ms.append(dt_ms)

                gt = gt_by_token[tok]
                conf_mat += occupancy.confusion_statistics(pred_np, gt)
                saved_preds.setdefault((sc_name, tok), {})[cfg_name] = (pred_np, prob_np)
                print(f'  [{cfg_name} | {sc_name}] {sname}/f{f_idx:02d}: {dt_ms/1000.0:.1f}s', flush=True)

            m = occupancy.summarize(conf_mat)
            metrics_rows.append(dict(
                config=cfg_name,
                scenario=sc_name,
                input_mode=prov_sample['input_mode'] if prov_sample else 'unknown',
                frame_count=len(eval_frames),
                iou_pct=round(float(m['occupancy_iou']) * 100.0, 2),
                miou_pct=round(float(m['semantic_miou']) * 100.0, 2),
                median_latency_ms=round(float(np.median(latencies_ms)), 1),
                peak_vram_mb=round(float(peak_vram_mb), 1),
            ))

        del model
        gc.collect()
        if args.device.startswith('cuda'):
            torch.cuda.empty_cache()

    # Alg 1D: Spatial Sensor-Health Log-Odds Adaptive Ensemble across available configs
    if len(cfg_names) >= 2:
        print('\n[Phase 3] === Evaluating Spatial Sensor-Health Adaptive Ensemble (Alg 1D) ===')
        for sc_name in scenarios:
            conf_mat = np.zeros((17, 17), dtype=np.int64)
            hw = SCENARIO_HEALTH_WEIGHTS.get(sc_name)
            t0 = time.perf_counter()
            for _, _, tok, _ in eval_frames:
                preds = saved_preds.get((sc_name, tok), {})
                if not preds:
                    continue
                ens_l, _ = spatial_sensor_health_ensemble(preds, health_weights=hw)
                conf_mat += occupancy.confusion_statistics(ens_l, gt_by_token[tok])
            dt_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, len(eval_frames))
            m = occupancy.summarize(conf_mat)
            metrics_rows.append(dict(
                config='ADAPTIVE_ENSEMBLE',
                scenario=sc_name,
                input_mode='clean_real' if sc_name == 'clean' else 'simulated_corruption',
                frame_count=len(eval_frames),
                iou_pct=round(float(m['occupancy_iou']) * 100.0, 2),
                miou_pct=round(float(m['semantic_miou']) * 100.0, 2),
                median_latency_ms=round(dt_ms, 1),
                peak_vram_mb=0.0,
            ))

    report = dict(
        schema_version='rav25_fusion_robustness_v1',
        analysis_only_no_vehicle_control=True,
        evaluated_frames=[dict(scene=s, frame_index=fi, sample_token=tok) for s, fi, tok, _ in eval_frames],
        results=metrics_rows,
    )
    rep_path = out_dir / 'robustness_report.json'
    rep_path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(f'\n[Phase 3] Done! Saved {rep_path}')
    for r in metrics_rows:
        print(f"  {r['config']:18s} | {r['scenario']:22s} | IoU={r['iou_pct']:5.2f}% | mIoU={r['miou_pct']:5.2f}% | {r['median_latency_ms']:.0f}ms")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
