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
    from tools.drone_stream.fusion import health, config_weights, streak_fraction
    weights = config_weights(*health(c_imgs,c_lidar,c_radar,c_l2i),streak_fraction(c_imgs))
    return prepared, prov, weights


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
    ap.add_argument('--reference',action='store_true',help='Use unoptimized upstream voxel packing and projections')
    ap.add_argument('--cache-logits',action='store_true',help='Save FP16 ensemble inputs for paired replay')
    ap.add_argument('--health-v31',action='store_true',help='Evaluate full-logit fusion using the disk cache')
    ap.add_argument('--paired-four',action='store_true',help='Keep the two historical frames and seeds first')
    ap.add_argument('--independent',action='store_true',help='Use indexed non-mini trainval validation scenes')
    ap.add_argument('--release-above-mib',type=int,default=3072,
                    help='Release unused CUDA blocks between frames above this reserved size, 0 disables')
    ap.add_argument('--out-dir', default='work/stress_test/fusion_robustness_v1')
    args = ap.parse_args()
    cfg_names = [c.strip().upper() for c in args.configs.split(',') if c.strip()]
    scenarios = [s.strip() for s in args.scenarios.split(',') if s.strip()]
    if args.health_v31:
        if set(cfg_names)!=set(CONFIG_SPECS):
            ap.error('--health-v31 requires all three configurations')
        args.cache_logits = True
    for label, names, choices in [('configs', cfg_names, CONFIG_SPECS),
                                  ('scenarios', scenarios, SUPPORTED_SCENARIOS)]:
        if not names or len(names) != len(set(names)) or set(names) - set(choices):
            ap.error(f'--{label} requires a non-empty subset without duplicates of {",".join(choices)}')
    if args.release_above_mib < 0:
        ap.error('Expected non-negative --release-above-mib')
    if args.frames < 1 or args.seed < 0:
        ap.error('Expected positive --frames and nonnegative --seed')

    import torch
    from mmengine.config import Config
    from mmdet3d.registry import MODELS
    from mmdet3d.utils import register_all_modules
    from nuscenes.nuscenes import NuScenes
    from tools import infer_nuscenes_mini as infer

    register_all_modules(init_default_scope=True)
    out_dir = resolve_repo_path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    configs = {}
    for name in cfg_names:
        cfg = Config.fromfile(str(resolve_repo_path(CONFIG_SPECS[name])))
        checkpoint = resolve_repo_path(cfg.load_from)
        if not checkpoint.is_file():
            raise FileNotFoundError(f'Missing {name} checkpoint: {checkpoint}')
        configs[name] = (cfg, checkpoint)

    if args.independent:
        from tools.corruption.independent import IndexedValidation
        if args.paired_four:
            ap.error('Independent validation excludes mini')
        nusc = IndexedValidation(resolve_repo_path('data/trainval-eval'),args.frames)
        eval_frames = nusc.frames
    else:
        nusc = NuScenes(version='v1.0-mini', dataroot=str(resolve_repo_path('data/nuscenes')), verbose=False)
        eval_frames = _select_eval_frames(nusc, args.frames)
    if args.paired_four:
        if args.frames!=4 or len(eval_frames)!=4:
            ap.error('Expected four frames')
        eval_frames = [eval_frames[i] for i in (0,2,1,3)]
    if len({row[2] for row in eval_frames}) != args.frames:
        raise ValueError(f'Only {len(eval_frames)} eligible frames for --frames {args.frames}')
    split = 'trainval_nonmini' if args.independent else 'mini_val'
    print(f'[Phase 3] Selected {len(eval_frames)} {split} frames x {len(scenarios)} scenarios x {len(cfg_names)} configs.')

    if args.independent:
        import zipfile, io, hashlib
        with zipfile.ZipFile(resolve_repo_path('data/downloads/val.zip')) as archive:
            names = {Path(p).name:p for p in archive.namelist()}
            gt_by_token = {tok:occupancy.sparse_to_dense(np.load(io.BytesIO(archive.read(names[p]))))[0]
                           for _,_,tok,p in eval_frames}
        digest = hashlib.sha256((ROOT/'tools/corruption/health_replay.py').read_bytes()).hexdigest()
        (out_dir/'selection.json').write_text(json.dumps(dict(split=split,frames=eval_frames,sha256=digest)))
    else:
        gt_by_token = {tok:occupancy.sparse_to_dense(np.load(p,allow_pickle=False))[0]
                       for _,_,tok,p in eval_frames}
    # Store compact (labels uint8, max_prob float16) in RAM for Adaptive Ensemble across configs.
    saved_preds: dict[tuple[str, str], dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    spatial = {}
    metrics_rows = []
    projections = {}

    for cfg_name, (cfg, ckpt_path) in configs.items():
        print(f'\n[Phase 3] === Loading {cfg_name} ({ckpt_path.name}) ===')
        model = MODELS.build(cfg.model)
        dummy_rep = {}
        infer.strict_load_checkpoint(model, ckpt_path, dummy_rep)
        model.to(args.device)
        model.eval()
        model.data_preprocessor.cpu()
        if not args.reference:
            from tools.online_stream.fast_occfusion_runtime import accelerate_preprocessor, install_cached_csr_view_transform
            accelerate_preprocessor(model.data_preprocessor)
            # Weather scenarios can alter calibration. Never reuse the fixed-rig approximation.
            projections[cfg_name] = install_cached_csr_view_transform(model,optimized=True,exact=True)

        for sc_name in scenarios:
            conf_mat = np.zeros((17, 17), dtype=np.int64)
            latencies_ms = []
            provenance = []
            peak_vram_mb = 0.0
            releases_ms = []
            reserved_mib = []
            prov_sample = None

            for f_i, (sname, f_idx, tok, _) in enumerate(eval_frames):
                prepared, prov, weights = _prepare_corrupted_frame(
                    nusc, sname, f_idx, cfg, model, sc_name, seed=args.seed + f_i * 17
                )
                spatial.setdefault((sc_name,tok),{})[cfg_name] = weights[cfg_name]
                prov_sample = prov
                provenance.append(prov)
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
                if args.cache_logits:
                    cache = out_dir / 'inputs'
                    cache.mkdir(exist_ok=True)
                    np.savez(cache/f'{sc_name}-{f_i}-{cfg_name}.npz', logits=logits_cpu.half().numpy(),
                             labels=pred_np, probability=prob_np, quality=weights[cfg_name],token=tok)
                    np.save(cache/f'gt-{f_i}.npy',gt)
                conf_mat += occupancy.confusion_statistics(pred_np, gt)
                saved_preds.setdefault((sc_name, tok), {})[cfg_name] = (pred_np, prob_np)
                print(f'  [{cfg_name} | {sc_name}] {sname}/f{f_idx:02d}: {dt_ms/1000.0:.1f}s', flush=True)
                del batch, prepared, logits, logits_cpu, max_p, pred_l
                if args.device.startswith('cuda'):
                    reserved_mib.append(torch.cuda.memory_reserved(args.device)/2**20)
                    if not args.reference and args.release_above_mib and reserved_mib[-1]>args.release_above_mib:
                        started = time.perf_counter()
                        torch.cuda.empty_cache()
                        releases_ms.append((time.perf_counter()-started)*1000)

            m = occupancy.summarize(conf_mat)
            metrics_rows.append(dict(
                config=cfg_name,
                scenario=sc_name,
                input_mode=prov_sample['input_mode'] if prov_sample else 'unknown',
                frame_count=len(eval_frames),
                iou_pct=round(float(m['occupancy_iou']) * 100.0, 2),
                miou_pct=round(float(m['semantic_miou']) * 100.0, 2),
                median_latency_ms=round(float(np.median(latencies_ms)), 1),
                frame_latency_ms=latencies_ms, provenance=provenance, reserved_mib=reserved_mib,
                cache_release_ms=releases_ms,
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
            summaries = []
            baseline = np.zeros_like(conf_mat)
            full = np.zeros_like(conf_mat)
            full_ms = []
            latencies_ms = []
            for index,(_, _, tok, _) in enumerate(eval_frames):
                preds = saved_preds[sc_name, tok]
                if set(preds) != set(cfg_names):
                    raise RuntimeError(f'Incomplete ensemble for {sc_name} {tok}')
                t0 = time.perf_counter()
                hw = spatial[sc_name,tok]
                summaries.append({k:float(v.mean()) for k,v in hw.items()})
                ens_l, _ = spatial_sensor_health_ensemble(preds, health_weights=hw)
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                conf_mat += occupancy.confusion_statistics(ens_l, gt_by_token[tok])
                frozen,_ = spatial_sensor_health_ensemble(preds,health_weights=SCENARIO_HEALTH_WEIGHTS[sc_name])
                baseline += occupancy.confusion_statistics(frozen,gt_by_token[tok])
                if args.health_v31:
                    from tools.corruption.health_replay import read_inputs, fuse
                    parts = read_inputs(out_dir/'inputs',sc_name,index,tok)
                    start = time.perf_counter()
                    labels = fuse([r['logits'] for r in parts],[r['quality'] for r in parts])
                    full_ms.append((time.perf_counter()-start)*1000)
                    full += occupancy.confusion_statistics(labels,gt_by_token[tok])
            if args.health_v31:
                summary = occupancy.summarize(full)
                metrics_rows.append(dict(config='SENSOR_HEALTH_V31',scenario=sc_name,
                    input_mode='clean_real' if sc_name=='clean' else 'simulated_corruption',
                    frame_count=len(eval_frames),iou_pct=round(100*summary['occupancy_iou'],2),
                    miou_pct=round(100*summary['semantic_miou'],2),frame_latency_ms=full_ms,
                    median_latency_ms=round(float(np.median(full_ms)),1),peak_vram_mb=0.0,
                    gate='bounded_full_logits_v31'))
            m = occupancy.summarize(conf_mat)
            metrics_rows.append(dict(
                config='ADAPTIVE_ENSEMBLE',
                frozen_miou_pct=round(float(occupancy.summarize(baseline)['semantic_miou'])*100,2),
                scenario=sc_name,
                input_mode='clean_real' if sc_name == 'clean' else 'simulated_corruption',
                frame_count=len(eval_frames),
                iou_pct=round(float(m['occupancy_iou']) * 100.0, 2),
                miou_pct=round(float(m['semantic_miou']) * 100.0, 2),
                median_latency_ms=round(float(np.median(latencies_ms)), 1),
                frame_latency_ms=latencies_ms, health_weights=summaries, gate='signal_spatial_v3',
                peak_vram_mb=0.0,
            ))

    report = dict(
        schema_version='rav25_fusion_robustness_v1',
        split=split,
        implementation='upstream' if args.reference else 'stable_voxel_packing_chunked_per_frame_csr',
        projection_stats=projections,
        release_above_mib=0 if args.reference else args.release_above_mib,
        seed=args.seed, configs=cfg_names, scenarios=scenarios, device=args.device,
        latency_scope=dict(model='forward + CPU softmax/argmax and conversion',
                           ensemble='CPU fusion only, excludes base models'),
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
