#!/usr/bin/env python3
"""Phase 1: Train and evaluate 4D Temporal Occupancy + Multi-Source Flow.

Trains Temporal4DOccFlowNet (Alg 2B) atop causal SE(3) + Box/Radar/History
kinematic priors (Alg 2A + 2C) on the 147 verified mini_train windows, and
evaluates 3 non-conflicting tiers on the 26 evaluation-only mini_val windows:
  1. persistence_v1       : O(t+h) = O(t), flow = 0 (cross-checked vs saved v1)
  2. kinematic_prior_v1   : Alg 2A + 2C analytical prior + multi-source flow
  3. temporal_4d_full_v1  : Alg 2A + 2B + 2C learned ConvGRU dual-head + priors

Outputs live strictly under work/forecasting/, leaving viewer work_dirs and
production SQLite untouched. Acquires VIEWER_GPU_LOCK on Linux when using CUDA.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from datetime import datetime, timezone
import gc
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import random
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.forecasting.flow_gt import (
    AnnotationFlowIndex,
    DYNAMIC_CLASS_IDS,
    FlowMetricsAccumulator,
    STATIC_BACKGROUND_CLASS_IDS,
    build_window_flow_targets,
    resolve_repo_path,
)
from tools.forecasting.protocol import HORIZONS_US, file_record, fingerprint


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json_atomic(path: Path, value: dict, *, replace: bool = False) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'{path.name}.{uuid.uuid4().hex}.pending')
    try:
        with tmp.open('x', encoding='utf-8', newline='\n') as stream:
            stream.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
            stream.flush()
            os.fsync(stream.fileno())
        if replace:
            os.replace(tmp, path)
        elif sys.platform == 'win32':
            os.rename(tmp, path)
        else:
            os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


@contextmanager
def gpu_lane_lock(lock_path: Path):
    if sys.platform != 'linux':
        yield
        return
    import fcntl
    lock_path = Path(lock_path)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open('a+') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as err:
            raise RuntimeError(f'GPU lane is busy: {lock_path}') from err
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def set_deterministic_seed(seed: int) -> None:
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class VerifiedAssetLoader:
    """Caches verified prediction NPZs and GT dense grids with SHA-256 checks."""

    def __init__(self, flow_index: AnnotationFlowIndex, root: Path = ROOT):
        self.flow_index = flow_index
        self.root = Path(root).resolve()
        self._pred_cache: dict[str, tuple] = {}
        self._gt_cache: dict[str, tuple] = {}

    def load_cached_frame(self, history_entry: dict):
        import numpy as np
        tok = history_entry['sample_token']
        if tok in self._pred_cache:
            return self._pred_cache[tok]

        cache_info = history_entry['history_input']['cache']
        if cache_info is None or cache_info.get('status') != 'valid_v1_prediction_cache':
            raise ValueError(f'Missing strict v1 cache for {tok}')

        folder = resolve_repo_path(cache_info['folder'], root=self.root)
        expected_hashes = cache_info['artifact_hashes']
        npz_bytes = (folder / 'occupancy.npz').read_bytes()
        md_bytes = (folder / 'metadata.json').read_bytes()
        if hashlib.sha256(npz_bytes).hexdigest() != expected_hashes['occupancy.npz']['sha256']:
            raise ValueError(f'occupancy.npz hash mismatch for {tok}')
        if hashlib.sha256(md_bytes).hexdigest() != expected_hashes['metadata.json']['sha256']:
            raise ValueError(f'metadata.json hash mismatch for {tok}')

        with np.load(BytesIO(npz_bytes), allow_pickle=False) as arc:
            labels = arc['labels'].astype(np.uint8)
            prob = arc['max_softmax_probability'].astype(np.float32)
        metadata = json.loads(md_bytes)
        if metadata['sample_token'] != tok:
            raise ValueError(f'Metadata token mismatch for {tok}')

        self._pred_cache[tok] = (labels, prob, metadata)
        return self._pred_cache[tok]

    def load_gt_dense(self, future_entry: dict):
        import numpy as np
        from tools import evaluate_occupancy as occupancy
        tok = future_entry['sample_token']
        if tok in self._gt_cache:
            return self._gt_cache[tok]

        gt_info = future_entry['target_gt']
        if gt_info.get('status') != 'valid_gt':
            raise ValueError(f'Invalid future GT for {tok}')
        gt_path = resolve_repo_path(gt_info['gt_path'], root=self.root)
        raw = gt_path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != gt_info['file']['sha256']:
            raise ValueError(f'Future GT hash mismatch for {tok}')
        dense, _ = occupancy.sparse_to_dense(np.load(BytesIO(raw), allow_pickle=False))
        self._gt_cache[tok] = dense
        return dense


def load_causal_window_inputs(
    window: dict,
    loader: VerifiedAssetLoader,
    detection_index,
    root: Path = ROOT,
):
    """Strictly causal input builder: reads ONLY history <= input_cutoff_us."""
    import numpy as np
    from tools.forecasting.geometry import anchor_from_source
    from tools.forecasting.kinematic_priors import build_causal_prior, fast_warp_grid

    anchor_tok = window['anchor_token']
    cutoff_us = int(window['input_cutoff_us'])
    if int(window['anchor_timestamp_us']) != cutoff_us:
        raise ValueError('Anchor timestamp differs from input cutoff')

    global_anchor = loader.flow_index.global_from_lidar(anchor_tok)

    aligned_lbls, aligned_probs, aligned_valids, times_us = [], [], [], []
    anchor_md = None
    for h_entry in window['history']:
        tok = h_entry['sample_token']
        ref_us = int(h_entry['reference_timestamp_us'])
        if ref_us > cutoff_us:
            raise ValueError(f'History timestamp {ref_us} > cutoff {cutoff_us}')
        lbl, prb, md = loader.load_cached_frame(h_entry)
        if tok == anchor_tok:
            transform = np.eye(4, dtype=np.float64)
            anchor_md = md
        else:
            transform = anchor_from_source(global_anchor, loader.flow_index.global_from_lidar(tok))

        warped, w_prob = fast_warp_grid(lbl, transform, source_prob=prb, fill_prob=0.0)
        aligned_lbls.append(warped.labels)
        aligned_probs.append(w_prob)
        aligned_valids.append(warped.valid)
        times_us.append(ref_us)

    if anchor_md is None or not aligned_valids[-1].all():
        raise ValueError(f'Incomplete anchor grid for window {window["window_id"]}')

    return build_causal_prior(
        aligned_labels=np.stack(aligned_lbls, axis=0),
        aligned_prob=np.stack(aligned_probs, axis=0),
        aligned_valid=np.stack(aligned_valids, axis=0),
        timestamps_us=tuple(times_us),
        input_cutoff_us=cutoff_us,
        anchor_metadata=anchor_md,
        detection_index=detection_index,
        root=root,
        materialize_3d=False,
    )


@dataclass(frozen=True)
class CompactTrainSample:
    """Memory-compact training window (~7.2 MB vs ~45 MB dense) for 8GB WSL hosts."""
    aligned_labels: object       # (3, 200, 200, 16) uint8
    aligned_prob_fp16: object    # (3, 200, 200, 16) float16
    rel_times_s: object          # (3,) float32
    fused_flow_bev: object       # (2, 200, 200) float32
    source_conf_bev: object      # (3, 200, 200) float32
    target_labels: object        # (3, 200, 200, 16) uint8
    dyn_indices: tuple           # 3 x int32 (N_h,)
    dyn_flows: tuple             # 3 x float32 (N_h, 3)
    static_packed: object        # packed bits for (3, 200, 200, 16) bool


def pack_train_sample(prior, warped_targets, flow_targets) -> CompactTrainSample:
    import numpy as np
    t_lbl = np.stack([t.labels for t in warped_targets], axis=0).astype(np.uint8)
    dyn_idx, dyn_flw, stat_masks = [], [], []
    for ft in flow_targets:
        flat_d = np.flatnonzero(ft.dynamic_valid.reshape(-1)).astype(np.int32)
        fl_vals = ft.flow_mps.reshape(-1, 3)[flat_d].astype(np.float32)
        dyn_idx.append(flat_d)
        dyn_flw.append(fl_vals)
        stat_masks.append(ft.static_valid)
    stat_packed = np.packbits(np.stack(stat_masks, axis=0).reshape(-1))
    return CompactTrainSample(
        aligned_labels=prior.aligned_labels,
        aligned_prob_fp16=prior.aligned_prob.astype(np.float16),
        rel_times_s=prior.rel_times_s,
        fused_flow_bev=prior.fused_flow_bev,
        source_conf_bev=prior.source_conf_bev,
        target_labels=t_lbl,
        dyn_indices=tuple(dyn_idx),
        dyn_flows=tuple(dyn_flw),
        static_packed=stat_packed,
    )


def unpack_train_sample(sample: CompactTrainSample):
    import numpy as np
    from tools import evaluate_occupancy as occupancy
    grid = occupancy.GRID
    vox_n = int(np.prod(grid))
    prob_f32 = sample.aligned_prob_fp16.astype(np.float32)
    valid = sample.aligned_labels != 255

    t_flow = np.zeros((3, vox_n, 3), dtype=np.float32)
    t_dyn = np.zeros((3, vox_n), dtype=bool)
    for h in range(3):
        idx = sample.dyn_indices[h]
        if len(idx):
            t_dyn[h, idx] = True
            t_flow[h, idx] = sample.dyn_flows[h]
    t_stat = np.unpackbits(sample.static_packed, count=3 * vox_n).astype(bool).reshape(3, *grid)
    return (
        sample.aligned_labels,
        prob_f32,
        valid,
        sample.rel_times_s,
        sample.fused_flow_bev,
        sample.source_conf_bev,
        sample.target_labels,
        t_flow.reshape(3, *grid, 3),
        t_dyn.reshape(3, *grid),
        t_stat,
    )


def load_offline_window_targets(window: dict, loader: VerifiedAssetLoader):
    """Offline-only target builder: future poses, GT grids, 3D flow, and tracks."""
    from tools.forecasting.geometry import anchor_from_source
    from tools.forecasting.kinematic_priors import fast_warp_grid

    anchor_tok = window['anchor_token']
    global_anchor = loader.flow_index.global_from_lidar(anchor_tok)

    warped_targets = []
    future_tokens = []
    for f_entry in window['future']:
        tok = f_entry['sample_token']
        dense = loader.load_gt_dense(f_entry)
        transform = anchor_from_source(global_anchor, loader.flow_index.global_from_lidar(tok))
        warped, _ = fast_warp_grid(dense, transform)
        warped_targets.append(warped)
        future_tokens.append(tok)

    flow_targets, tracks = build_window_flow_targets(
        loader.flow_index,
        anchor_token=anchor_tok,
        future_tokens=future_tokens,
        warped_targets=warped_targets,
        nominal_horizons_us=HORIZONS_US,
    )
    return warped_targets, flow_targets, tracks


def save_comparison_plot(
    path: Path,
    persistence_occ,
    learned_occ,
    learned_flow,
    warped_targets,
    palette,
    window_id: str,
    scene_name: str,
) -> None:
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.colors import ListedColormap

    def bev(labels):
        occupied = (labels != 0) & (labels != 255)
        last = np.where(occupied, np.arange(labels.shape[2]), -1).max(axis=2)
        xy = np.take_along_axis(labels, np.maximum(last, 0)[..., None], axis=2)[..., 0]
        xy[last < 0] = 0
        return np.ma.array(xy.T, mask=~(labels != 255).any(axis=2).T)

    colors = np.asarray(palette, dtype=np.float64)[:17] / 255.0
    cmap = ListedColormap(colors)
    cmap.set_bad('#77818a')

    fig, axes = plt.subplots(3, 3, figsize=(14, 12.5), constrained_layout=True)
    titles = ('Persistence Baseline (Flow=0)', 'Learned 4D + Multi-Source Flow', 'Offline Future GT')

    # Grid coordinates for sparse quiver overlay on BEV
    step = 6
    gx = -50.0 + (np.arange(0, 200, step) + 0.5) * 0.5
    gy = -50.0 + (np.arange(0, 200, step) + 0.5) * 0.5
    qx, qy = np.meshgrid(gx, gy, indexing='ij')

    for h in range(3):
        panels = (persistence_occ[h], learned_occ[h], warped_targets[h].labels)
        for col, data in enumerate(panels):
            ax = axes[h, col]
            ax.imshow(bev(data), origin='lower', extent=(-50, 50, -50, 50),
                      cmap=cmap, vmin=-0.5, vmax=16.5, interpolation='nearest')
            if col == 1:
                # Max speed across Z slices for BEV quiver display
                fl = learned_flow[h]  # (200, 200, 16, 3)
                spd_z = np.hypot(fl[..., 0], fl[..., 1])
                top_z = spd_z.argmax(axis=2)
                vx_bev = np.take_along_axis(fl[..., 0], top_z[..., None], axis=2)[..., 0]
                vy_bev = np.take_along_axis(fl[..., 1], top_z[..., None], axis=2)[..., 0]
                sub_vx = vx_bev[::step, ::step]
                sub_vy = vy_bev[::step, ::step]
                sub_sp = np.hypot(sub_vx, sub_vy)
                moving = sub_sp >= 0.75
                if moving.any():
                    ax.quiver(
                        qx[moving], qy[moving], sub_vx[moving], sub_vy[moving],
                        color='#ff1744', angles='xy', scale_units='xy', scale=1.5,
                        width=0.004, headwidth=3.5, zorder=5,
                    )
            ax.set_title(f'{titles[col]} (+{(h + 1) * 0.5:.1f}s)', fontsize=10)
            ax.set_xlabel('anchor LiDAR x (m)')
            ax.set_ylabel('anchor LiDAR y (m)')

    fig.suptitle(
        f'Phase 1 4D Occupancy & Flow ({scene_name} | window {window_id[:12]})\n'
        'Red arrows = predicted occupancy flow (m/s) in native anchor LIDAR_TOP; gray = OOB/ignore.',
        fontsize=11,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=115)
    plt.close(fig)


def evaluate_tier(
    name: str,
    val_windows: list[dict],
    val_priors: list,
    val_targets: list,
    predictor_fn,
    palette: list,
    out_dir: Path | None = None,
    save_examples: set[str] | None = None,
    persistence_preds_by_id: dict | None = None,
) -> dict:
    """Evaluate one forecasting tier across all 26 validation windows."""
    import numpy as np
    from tools import evaluate_occupancy as occupancy
    from tools.forecasting import evaluation as occ_eval

    conf_sums = {h: np.zeros((17, 17), dtype=np.int64) for h in HORIZONS_US}
    flow_acc = FlowMetricsAccumulator(HORIZONS_US)
    forward_times_ms: list[float] = []
    perturbation_checks = []

    for idx, (win, prior, (warped_targets, flow_targets, tracks)) in enumerate(
        zip(val_windows, val_priors, val_targets)
    ):
        wid = win['window_id']
        # Predict BEFORE reading or comparing against any target values.
        pred_occ, pred_flow, fwd_ms = predictor_fn(prior, is_warmup=(idx == 0))
        if idx > 0 and fwd_ms is not None:
            forward_times_ms.append(float(fwd_ms))

        # Verify strict independence from future GT mutations on example windows.
        if save_examples and wid in save_examples:
            digest_before = hashlib.sha256(
                pred_occ.tobytes() + pred_flow.tobytes()
            ).hexdigest()
            backups = [t.labels.copy() for t in warped_targets]
            try:
                for t in warped_targets:
                    t.labels[:] = 7
                occ_check, flow_check, _ = predictor_fn(prior, is_warmup=True)
                digest_after = hashlib.sha256(
                    occ_check.tobytes() + flow_check.tobytes()
                ).hexdigest()
            finally:
                for t, b in zip(warped_targets, backups):
                    t.labels[:] = b
            if digest_before != digest_after:
                raise RuntimeError(f'Future GT leakage detected in tier {name} on {wid}')
            perturbation_checks.append(dict(window_id=wid, passed=True, sha256=digest_before))

        for h_idx, h_us in enumerate(HORIZONS_US):
            t_occ = warped_targets[h_idx]
            mat = occ_eval.statistics(pred_occ[h_idx], t_occ.labels, t_occ.in_bounds, t_occ.known)
            conf_sums[h_us] += mat

        flow_acc.update(pred_flow, flow_targets, tracks, pred_occ_horizons=pred_occ)

        if (
            out_dir is not None
            and save_examples
            and wid in save_examples
            and persistence_preds_by_id is not None
        ):
            save_comparison_plot(
                out_dir / 'examples' / f'{win["scene"]}_{wid[:12]}_comparison.png',
                persistence_occ=persistence_preds_by_id[wid],
                learned_occ=pred_occ,
                learned_flow=pred_flow,
                warped_targets=warped_targets,
                palette=palette,
                window_id=wid,
                scene_name=win['scene'],
            )

    occ_by_horizon = []
    for h_us in HORIZONS_US:
        summary = occupancy.summarize(conf_sums[h_us])
        occ_by_horizon.append(dict(
            horizon_us=h_us,
            window_count=len(val_windows),
            valid_voxel_count=summary['valid_voxel_count'],
            occupancy_iou=summary['occupancy_iou'],
            semantic_miou=summary['semantic_miou'],
            per_class_semantic=summary['per_class_semantic'],
            confusion_matrix=summary['confusion_matrix'],
        ))

    mean_iou = float(np.mean([x['occupancy_iou'] for x in occ_by_horizon]))
    mean_miou = float(np.mean([x['semantic_miou'] for x in occ_by_horizon]))

    latency = None
    if forward_times_ms:
        latency = dict(
            measured_windows_excluding_warmup=len(forward_times_ms),
            median_ms=float(np.median(forward_times_ms)),
            p95_ms=float(np.percentile(forward_times_ms, 95)),
            mean_ms=float(np.mean(forward_times_ms)),
        )

    return dict(
        tier=name,
        window_count=len(val_windows),
        mean_occupancy_iou=mean_iou,
        mean_semantic_miou=mean_miou,
        occupancy_by_horizon=occ_by_horizon,
        flow_and_trajectory=flow_acc.summarize(),
        forward_latency=latency,
        future_gt_perturbation_checks=perturbation_checks,
    )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--readiness-root', type=Path,
                        default=ROOT / 'work/forecasting/training_readiness_after_cache_v1')
    parser.add_argument('--persistence-root', type=Path,
                        default=ROOT / 'work/forecasting/persistence_v1')
    parser.add_argument('--data-root', type=Path, default=ROOT / 'data/nuscenes')
    parser.add_argument('--detection-benchmark-root', type=Path,
                        default=ROOT / 'work_dirs/benchmark_detection_mini_val')
    parser.add_argument('--out-dir', type=Path,
                        default=ROOT / 'work/forecasting/temporal_4d_v1')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--epochs', type=int, default=14)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--lr', type=float, default=8e-4)
    parser.add_argument('--bev-dim', type=int, default=64)
    parser.add_argument('--seed', type=int, default=20261215)
    parser.add_argument('--pilot', action='store_true',
                        help='Quick smoke test on 6 train windows / 4 val windows, 2 epochs.')
    parser.add_argument('--gpu-lock', type=Path,
                        default=Path(os.environ.get('VIEWER_GPU_LOCK', ROOT / 'work/inference-worker/gpu.lock')))
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    started = time.perf_counter()

    out_dir = args.out_dir.resolve()
    forecasting_parent = (ROOT / 'work/forecasting').resolve()
    if not out_dir.is_relative_to(forecasting_parent) or out_dir == forecasting_parent:
        raise SystemExit('--out-dir must be a fresh subdirectory under work/forecasting/')
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f'Output directory already exists and is non-empty: {out_dir}')

    import numpy as np
    import torch
    from tools import evaluate_occupancy as occupancy
    from tools.forecasting.kinematic_priors import (
        SavedDetectionVelocityIndex,
        materialize_horizon_priors,
    )
    from tools.forecasting.persistence import HistoryInputs, predict as predict_persistence
    from tools.forecasting.temporal_model import Temporal4DOccFlowNet, temporal_multitask_loss

    readiness_root = args.readiness_root.resolve()
    readiness = json.loads((readiness_root / 'readiness_report.json').read_bytes())
    train_manifest = json.loads((readiness_root / 'train_manifest.json').read_bytes())
    val_manifest = json.loads((readiness_root / 'validation_manifest.json').read_bytes())
    spec = json.loads((readiness_root / 'protocol.json').read_bytes())

    if readiness.get('status') != 'ready' or readiness.get('blockers'):
        raise SystemExit(f'Temporal training readiness is not ready: {readiness.get("blockers")}')
    if set(train_manifest['official_scenes']) & set(val_manifest['official_scenes']):
        raise SystemExit('Train and validation scene sets overlap!')
    if val_manifest.get('purpose') != 'evaluation_only_not_training':
        raise SystemExit('Validation manifest must remain evaluation_only_not_training')

    train_windows = [w for w in train_manifest['windows'] if w['status'] == 'ready']
    val_windows = [w for w in val_manifest['windows'] if w['status'] == 'ready']
    if len(train_windows) != 147 or len(val_windows) != 26:
        raise SystemExit(f'Expected 147 train / 26 val ready windows, got {len(train_windows)} / {len(val_windows)}')

    # Verify exact validation window ID agreement with historical persistence_v1.
    pers_report = json.loads((args.persistence_root.resolve() / 'forecasting_report.json').read_bytes())
    if [w['window_id'] for w in val_windows] != pers_report['selected_window_ids']:
        raise SystemExit('Validation window ordering/IDs drifted from persistence_v1!')

    if args.pilot:
        train_windows = train_windows[:6]
        val_windows = val_windows[:4]
        args.epochs = min(args.epochs, 2)

    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise SystemExit('CUDA device requested but torch.cuda.is_available() is False')

    lock_ctx = gpu_lane_lock(args.gpu_lock) if device.type == 'cuda' else nullcontext()
    with lock_ctx:
        out_dir.mkdir(parents=True, exist_ok=True)
        set_deterministic_seed(args.seed)

        print('Indexing nuScenes annotations/poses and saved CenterPoint velocities...', flush=True)
        flow_index = AnnotationFlowIndex(args.data_root)
        asset_loader = VerifiedAssetLoader(flow_index, root=ROOT)
        det_index = SavedDetectionVelocityIndex(args.detection_benchmark_root, root=ROOT)

        print(f'Loading & SHA-verifying {len(train_windows)} train windows (CPU, compact RAM mode)...', flush=True)
        t_load0 = time.perf_counter()
        train_samples: list[CompactTrainSample] = []
        palette = None
        for idx_w, w in enumerate(train_windows, 1):
            pr = load_causal_window_inputs(w, asset_loader, det_index, root=ROOT)
            w_t, f_t, _ = load_offline_window_targets(w, asset_loader)
            if palette is None:
                palette = next(iter(asset_loader._pred_cache.values()))[2]['palette']
            train_samples.append(pack_train_sample(pr, w_t, f_t))
            del pr, w_t, f_t
            if idx_w % 25 == 0 or idx_w == len(train_windows):
                print(f'  train windows packed: {idx_w}/{len(train_windows)} ({time.perf_counter()-t_load0:.1f}s)', flush=True)

        # Free frame caches before CUDA training so WSL host RAM stays well below 2.5 GB.
        asset_loader._pred_cache.clear()
        asset_loader._gt_cache.clear()
        gc.collect()

        # Build model and train strictly on mini_train windows (mini_val not even loaded yet!).
        if device.type == 'cuda':
            torch.cuda.set_device(device)
            torch.cuda.reset_peak_memory_stats(device)

        model = Temporal4DOccFlowNet(bev_dim=args.bev_dim).to(device)
        param_count = sum(p.numel() for p in model.parameters())
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, args.epochs), eta_min=args.lr * 0.08
        )

        accum_steps = max(1, int(args.batch_size))
        print(
            f'Training Temporal4DOccFlowNet ({param_count:,} params) for {args.epochs} epochs '
            f'on {device} (micro-batch=1, grad_accum={accum_steps})...',
            flush=True,
        )
        train_start = time.perf_counter()
        history_logs = []
        indices = list(range(len(train_samples)))

        for epoch in range(1, args.epochs + 1):
            model.train()
            ep_start = time.perf_counter()
            rng = random.Random(args.seed + epoch)
            shuffled = indices.copy()
            rng.shuffle(shuffled)

            running = dict(total=0.0, ce=0.0, geo_dice=0.0, flow_dyn=0.0, flow_stat=0.0)
            steps = 0
            optimizer.zero_grad(set_to_none=True)

            for step_i, idx in enumerate(shuffled, 1):
                (
                    a_lbl, a_prb, a_val, a_rt, f_bev, c_bev,
                    t_lbl, t_flw, t_dyn, t_stat,
                ) = unpack_train_sample(train_samples[idx])
                plog, pflw = materialize_horizon_priors(a_lbl, a_prb, a_val, f_bev)

                out = model(
                    aligned_labels=torch.from_numpy(a_lbl[None]).to(device),
                    aligned_prob=torch.from_numpy(a_prb[None]).to(device),
                    aligned_valid=torch.from_numpy(a_val[None]).to(device),
                    rel_times_s=torch.from_numpy(a_rt[None]).to(device),
                    fused_flow_bev=torch.from_numpy(f_bev[None]).to(device),
                    source_conf_bev=torch.from_numpy(c_bev[None]).to(device),
                    prior_logits=torch.from_numpy(plog[None]).to(device),
                    prior_flow_3d=torch.from_numpy(pflw[None]).to(device),
                )
                loss, stats = temporal_multitask_loss(
                    occ_logits=out['occ_logits'],
                    flow_pred=out['flow_mps'],
                    target_labels=torch.from_numpy(t_lbl[None]).to(device),
                    target_flow=torch.from_numpy(t_flw[None]).to(device),
                    dynamic_flow_valid=torch.from_numpy(t_dyn[None]).to(device),
                    static_flow_valid=torch.from_numpy(t_stat[None]).to(device),
                )
                (loss / accum_steps).backward()
                del out, loss, plog, pflw, a_prb, a_val, t_flw, t_dyn, t_stat

                if step_i % accum_steps == 0 or step_i == len(shuffled):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

                for k in running:
                    running[k] += stats[k]
                steps += 1

            scheduler.step()
            avg_stats = {k: v / max(1, steps) for k, v in running.items()}
            ep_rec = dict(
                epoch=epoch,
                lr=float(scheduler.get_last_lr()[0]),
                wall_s=time.perf_counter() - ep_start,
                losses=avg_stats,
                occ_residual_scale=[float(x) for x in model.occ_residual_scale.detach().cpu().tolist()],
            )
            history_logs.append(ep_rec)
            print(
                f"Epoch {epoch:02d}/{args.epochs:02d} | loss={avg_stats['total']:.4f} "
                f"(ce={avg_stats['ce']:.4f}, dice={avg_stats['geo_dice']:.4f}, "
                f"flow_dyn={avg_stats['flow_dyn']:.4f}, flow_stat={avg_stats['flow_stat']:.4f}) "
                f"| {ep_rec['wall_s']:.1f}s",
                flush=True,
            )

        train_wall_s = time.perf_counter() - train_start
        train_vram = dict(
            peak_allocated_bytes=int(torch.cuda.max_memory_allocated(device)) if device.type == 'cuda' else None,
            peak_reserved_bytes=int(torch.cuda.max_memory_reserved(device)) if device.type == 'cuda' else None,
        )

        # Free training dataset completely before loading the 26 validation windows!
        del train_samples
        gc.collect()
        if device.type == 'cuda':
            torch.cuda.empty_cache()

        print(f'Loading & SHA-verifying {len(val_windows)} evaluation-only val windows (CPU)...', flush=True)
        t_load1 = time.perf_counter()
        val_priors, val_targets = [], []
        for idx_w, w in enumerate(val_windows, 1):
            val_priors.append(load_causal_window_inputs(w, asset_loader, det_index, root=ROOT))
            val_targets.append(load_offline_window_targets(w, asset_loader))
            if idx_w % 13 == 0 or idx_w == len(val_windows):
                print(f'  val windows loaded: {idx_w}/{len(val_windows)} ({time.perf_counter()-t_load1:.1f}s)', flush=True)
        asset_loader._pred_cache.clear()
        asset_loader._gt_cache.clear()
        gc.collect()

        ckpt_path = out_dir / 'checkpoint_temporal_4d.pt'
        torch.save(dict(
            kind='rav25_temporal_4d_occ_flow_v1',
            seed=args.seed,
            epochs=args.epochs,
            bev_dim=args.bev_dim,
            parameter_count=param_count,
            protocol_fingerprint=readiness['protocol_fingerprint'],
            state_dict=model.state_dict(),
        ), ckpt_path)
        write_json_atomic(out_dir / 'training_history.json', dict(
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed,
            train_window_count=len(train_windows),
            parameter_count=param_count,
            train_wall_s=train_wall_s,
            train_vram=train_vram,
            history=history_logs,
        ))

        # --- Evaluate 3 complementary tiers on the 26 mini_val windows ---
        print('Evaluating Tier 1 (persistence_v1), Tier 2 (kinematic_prior_v1), Tier 3 (temporal_4d_full_v1)...', flush=True)
        example_ids = set()
        for sc in sorted({w['scene'] for w in val_windows}):
            example_ids.add(next(w['window_id'] for w in val_windows if w['scene'] == sc))
        example_ids.add(val_windows[-1]['window_id'])

        persistence_preds_by_id = {}

        def predict_tier1_persistence(prior, is_warmup=False):
            t0 = time.perf_counter()
            dummy_times = (-1_000_000, -500_000, 0)
            hist = HistoryInputs(
                labels=prior.aligned_labels,
                valid=prior.aligned_valid,
                timestamps_us=dummy_times,
                used_sensor_timestamps_us=((-1_000_000,), (-500_000,), (0,)),
                anchor_timestamp_us=0,
                input_cutoff_us=0,
            )
            occ = predict_persistence(hist)
            flow = np.zeros((3, *occupancy.GRID, 3), dtype=np.float32)
            return occ, flow, (time.perf_counter() - t0) * 1000.0

        for w, pr in zip(val_windows, val_priors):
            occ_p, _, _ = predict_tier1_persistence(pr)
            persistence_preds_by_id[w['window_id']] = occ_p

        tier1 = evaluate_tier(
            'persistence_v1', val_windows, val_priors, val_targets,
            predict_tier1_persistence, palette, save_examples=example_ids,
        )

        # Cross-check Tier 1 confusion matrices against saved work/forecasting/persistence_v1!
        if not args.pilot:
            saved_pers = json.loads((args.persistence_root.resolve() / 'metrics_by_horizon.json').read_bytes())
            for h_new, h_old in zip(tier1['occupancy_by_horizon'], saved_pers['horizons']):
                if h_new['confusion_matrix'] != h_old['metrics']['confusion_matrix']:
                    raise RuntimeError(f'Persistence baseline confusion drift at horizon {h_new["horizon_us"]}')

        def predict_tier2_prior(prior, is_warmup=False):
            t0 = time.perf_counter()
            plog, pflw = materialize_horizon_priors(
                prior.aligned_labels, prior.aligned_prob, prior.aligned_valid, prior.fused_flow_bev
            )
            occ = plog.argmax(axis=-1).astype(np.uint8)
            return occ, pflw, (time.perf_counter() - t0) * 1000.0

        tier2 = evaluate_tier(
            'kinematic_prior_v1', val_windows, val_priors, val_targets,
            predict_tier2_prior, palette, save_examples=example_ids,
        )

        model.eval()
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)

        def predict_tier3_learned(prior, is_warmup=False):
            plog, pflw = materialize_horizon_priors(
                prior.aligned_labels, prior.aligned_prob, prior.aligned_valid, prior.fused_flow_bev
            )
            with torch.inference_mode():
                t_lbl = torch.from_numpy(prior.aligned_labels[None]).to(device)
                t_prb = torch.from_numpy(prior.aligned_prob[None]).to(device)
                t_val = torch.from_numpy(prior.aligned_valid[None]).to(device)
                t_rt = torch.from_numpy(prior.rel_times_s[None]).to(device)
                t_fbev = torch.from_numpy(prior.fused_flow_bev[None]).to(device)
                t_cbev = torch.from_numpy(prior.source_conf_bev[None]).to(device)
                t_plog = torch.from_numpy(plog[None]).to(device)
                t_pflw = torch.from_numpy(pflw[None]).to(device)

                if device.type == 'cuda':
                    torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                out = model(t_lbl, t_prb, t_val, t_rt, t_fbev, t_cbev, t_plog, t_pflw)
                if device.type == 'cuda':
                    torch.cuda.synchronize(device)
                fwd_ms = (time.perf_counter() - t0) * 1000.0

                occ = out['occ_logits'][0].argmax(dim=-1).cpu().numpy().astype(np.uint8)
                flow = out['flow_mps'][0].cpu().numpy().astype(np.float32)

            # Enforce zero phantom flow on cells predicted as free or static background.
            static_or_free = (occ == 0) | np.isin(occ, list(STATIC_BACKGROUND_CLASS_IDS))
            flow[static_or_free] = 0.0
            return occ, flow, fwd_ms

        tier3 = evaluate_tier(
            'temporal_4d_full_v1', val_windows, val_priors, val_targets,
            predict_tier3_learned, palette, out_dir=out_dir,
            save_examples=example_ids, persistence_preds_by_id=persistence_preds_by_id,
        )

        infer_vram = dict(
            peak_allocated_bytes=int(torch.cuda.max_memory_allocated(device)) if device.type == 'cuda' else None,
            peak_reserved_bytes=int(torch.cuda.max_memory_reserved(device)) if device.type == 'cuda' else None,
        )

        comparison = dict(
            persistence_v1=tier1,
            kinematic_prior_v1=tier2,
            temporal_4d_full_v1=tier3,
            delta_full_vs_persistence=dict(
                mean_occupancy_iou_diff=tier3['mean_occupancy_iou'] - tier1['mean_occupancy_iou'],
                mean_semantic_miou_diff=tier3['mean_semantic_miou'] - tier1['mean_semantic_miou'],
                pooled_dynamic_epe_diff_mps=(
                    (tier3['flow_and_trajectory']['pooled_dynamic_epe_mps'] or 0.0)
                    - (tier1['flow_and_trajectory']['pooled_dynamic_epe_mps'] or 0.0)
                ),
                ADE_diff_m=(
                    (tier3['flow_and_trajectory']['ADE_m'] or 0.0)
                    - (tier1['flow_and_trajectory']['ADE_m'] or 0.0)
                ),
                FDE_diff_m=(
                    (tier3['flow_and_trajectory']['FDE_m'] or 0.0)
                    - (tier1['flow_and_trajectory']['FDE_m'] or 0.0)
                ),
            ),
        )
        write_json_atomic(out_dir / 'comparison_metrics.json', comparison)

        report = dict(
            kind='rav25_phase1_temporal_4d_flow_report',
            status='complete',
            pilot=bool(args.pilot),
            completed_at_utc=utc_now(),
            protocol_fingerprint=readiness['protocol_fingerprint'],
            protocol_base=spec['name'],
            splits=dict(
                train_split='mini_train',
                train_windows=len(train_windows),
                val_split='mini_val',
                val_windows=len(val_windows),
                train_val_disjoint=True,
                val_used_in_training=False,
                persistence_v1_exact_confusion_match=(not args.pilot),
            ),
            algorithms=dict(
                alg_2a='SE(3) Ego-Motion Alignment & Multi-Frame Static Log-Odds Decay Prior',
                alg_2b='BEV-Collapsed Multi-Scale Residual ConvGRU Dual-Head (Occupancy + 3D Flow)',
                alg_2c='Confidence-Weighted CenterPoint Box + Radar Doppler + History Cluster Velocity Anchor',
                gt_flow='Deterministic rigid-body SE(3) instance_token box velocity in anchor LIDAR_TOP',
            ),
            model=dict(
                checkpoint=str(ckpt_path),
                checkpoint_record=file_record(ckpt_path),
                parameter_count=param_count,
                bev_dim=args.bev_dim,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                seed=args.seed,
            ),
            telemetry=dict(
                device=str(device),
                gpu_name=torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
                train_wall_s=train_wall_s,
                total_wall_s=time.perf_counter() - started,
                train_vram=train_vram,
                inference_vram=infer_vram,
                neural_head_forward_latency=tier3['forward_latency'],
            ),
            summary_table=[
                dict(
                    tier=t['tier'],
                    mean_occupancy_iou_pct=round(t['mean_occupancy_iou'] * 100.0, 4),
                    mean_semantic_miou_pct=round(t['mean_semantic_miou'] * 100.0, 4),
                    iou_05s_pct=round(t['occupancy_by_horizon'][0]['occupancy_iou'] * 100.0, 4),
                    iou_10s_pct=round(t['occupancy_by_horizon'][1]['occupancy_iou'] * 100.0, 4),
                    iou_15s_pct=round(t['occupancy_by_horizon'][2]['occupancy_iou'] * 100.0, 4),
                    miou_05s_pct=round(t['occupancy_by_horizon'][0]['semantic_miou'] * 100.0, 4),
                    miou_10s_pct=round(t['occupancy_by_horizon'][1]['semantic_miou'] * 100.0, 4),
                    miou_15s_pct=round(t['occupancy_by_horizon'][2]['semantic_miou'] * 100.0, 4),
                    dynamic_epe_mps=t['flow_and_trajectory']['pooled_dynamic_epe_mps'],
                    moving_epe_mps=t['flow_and_trajectory']['pooled_moving_epe_mps'],
                    stationary_dynamic_epe_mps=t['flow_and_trajectory']['pooled_stationary_dynamic_epe_mps'],
                    static_epe_mps=t['flow_and_trajectory']['pooled_static_epe_mps'],
                    ADE_m=t['flow_and_trajectory']['ADE_m'],
                    FDE_m=t['flow_and_trajectory']['FDE_m'],
                    moving_ADE_m=t['flow_and_trajectory']['moving_ADE_m'],
                    moving_FDE_m=t['flow_and_trajectory']['moving_FDE_m'],
                )
                for t in (tier1, tier2, tier3)
            ],
            provenance=dict(
                readiness_report=file_record(readiness_root / 'readiness_report.json'),
                train_manifest=file_record(readiness_root / 'train_manifest.json'),
                validation_manifest=file_record(readiness_root / 'validation_manifest.json'),
                scripts={
                    rel: file_record(ROOT / rel)
                    for rel in (
                        'tools/train_temporal_4d.py',
                        'tools/forecasting/flow_gt.py',
                        'tools/forecasting/kinematic_priors.py',
                        'tools/forecasting/temporal_model.py',
                    )
                },
            ),
        )
        write_json_atomic(out_dir / 'temporal_4d_report.json', report)
        print(json.dumps(dict(
            status='complete',
            out_dir=str(out_dir),
            summary=report['summary_table'],
            head_latency_ms=tier3['forward_latency'],
        ), indent=2), flush=True)
        return 0


if __name__ == '__main__':
    raise SystemExit(main())
