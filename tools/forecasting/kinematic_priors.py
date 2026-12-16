"""Causal multi-source motion priors and occupancy advection (Alg 2A + Alg 2C).

Strictly causal: every input (history occupancy caches, raw radar Doppler sweeps,
and optional saved CenterPoint 3D boxes) is verified to have timestamp <= anchor
input_cutoff_us. Zero access to future poses, future predictions, or GT.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np

from tools import evaluate_occupancy as occupancy
from tools.forecasting.flow_gt import (
    DYNAMIC_CLASS_IDS,
    ROOT,
    STATIC_BACKGROUND_CLASS_IDS,
    resolve_repo_path,
)
from tools.forecasting.geometry import WarpedLabels, centres, pull_labels, se3
from tools.forecasting.protocol import HORIZONS_US

_FLAT_CENTRES_CACHE: dict[tuple, np.ndarray] = {}
_RADAR_PCD_CACHE: dict[str, np.ndarray] = {}


def _get_flat_centres(bounds=occupancy.BOUNDS, voxel_size=occupancy.VOXEL_SIZE,
                      grid=occupancy.GRID) -> np.ndarray:
    key = (tuple(bounds), tuple(voxel_size), tuple(grid))
    arr = _FLAT_CENTRES_CACHE.get(key)
    if arr is None:
        idx = np.column_stack(np.unravel_index(np.arange(int(np.prod(grid))), grid, order='C'))
        arr = centres(idx, bounds, voxel_size)  # float64 (640000, 3)
        _FLAT_CENTRES_CACHE[key] = arr
    return arr


def fast_warp_grid(
    source_labels: np.ndarray,
    anchor_from_source_matrix: np.ndarray,
    source_prob: np.ndarray | None = None,
    fill_prob: float = 0.0,
    bounds=occupancy.BOUNDS,
    voxel_size=occupancy.VOXEL_SIZE,
    grid=occupancy.GRID,
) -> tuple[WarpedLabels, np.ndarray | None]:
    """Single-pass vectorized SE(3) pull warp, bitwise-equivalent to pull_labels."""
    grid = tuple(grid)
    source_labels = np.asarray(source_labels)
    mat = se3(anchor_from_source_matrix)
    if np.allclose(mat, np.eye(4), rtol=0.0, atol=1e-12):
        in_b = np.ones(grid, dtype=bool)
        kn = source_labels != 255
        w_lbl = WarpedLabels(source_labels.astype(np.uint8, copy=True), in_b, kn)
        w_prb = np.asarray(source_prob, dtype=np.float32).copy() if source_prob is not None else None
        return w_lbl, w_prb

    minimum = np.asarray(bounds[:3], dtype=np.float64)
    maximum = np.asarray(bounds[3:], dtype=np.float64)
    size = np.asarray(voxel_size, dtype=np.float64)
    inv_mat = np.linalg.inv(mat)
    flat_pts = _get_flat_centres(bounds, voxel_size, grid)
    points = flat_pts @ inv_mat[:3, :3].T + inv_mat[:3, 3]

    inside = np.all((points >= minimum) & (points < maximum), axis=1)
    lookup = np.floor((points[inside] - minimum) / size).astype(np.int64)
    lx, ly, lz = lookup[:, 0], lookup[:, 1], lookup[:, 2]

    out_lbl = np.full(source_labels.size, 255, dtype=np.uint8)
    vals = source_labels[lx, ly, lz]
    out_lbl[inside] = vals
    known = np.zeros(source_labels.size, dtype=bool)
    known[inside] = vals != 255

    w_prb = None
    if source_prob is not None:
        src_p = np.asarray(source_prob, dtype=np.float32)
        out_p = np.full(source_labels.size, float(fill_prob), dtype=np.float32)
        out_p[inside] = src_p[lx, ly, lz]
        w_prb = out_p.reshape(grid)

    return WarpedLabels(out_lbl.reshape(grid), inside.reshape(grid), known.reshape(grid)), w_prb

# Physical maximum plausible speed (m/s) per semantic class for causal prior clipping.
CLASS_MAX_SPEED_MPS = {
    1: 2.0,    # barrier
    2: 15.0,   # bicycle
    3: 30.0,   # bus
    4: 35.0,   # car
    5: 18.0,   # construction_vehicle
    6: 30.0,   # motorcycle
    7: 6.0,    # pedestrian
    8: 2.0,    # traffic_cone
    9: 30.0,   # trailer
    10: 30.0,  # truck
}

CENTERPOINT_NAME_TO_OCC_CLASS = {
    'barrier': 1,
    'bicycle': 2,
    'bus': 3,
    'car': 4,
    'construction_vehicle': 5,
    'motorcycle': 6,
    'pedestrian': 7,
    'traffic_cone': 8,
    'trailer': 9,
    'truck': 10,
}


def warp_scalar_grid(source: np.ndarray, anchor_from_source_matrix: np.ndarray,
                     fill_value: float = 0.0,
                     bounds=occupancy.BOUNDS, voxel_size=occupancy.VOXEL_SIZE,
                     grid=occupancy.GRID, chunk_size: int = 100_000) -> np.ndarray:
    """Pull-resample a float32 XYZ grid (e.g. max_softmax_probability) via SE(3)."""
    from tools.forecasting.geometry import centres, transform_points
    source = np.asarray(source, dtype=np.float32)
    grid = tuple(grid)
    if source.shape != grid:
        raise ValueError(f'Expected scalar grid {grid}, got {source.shape}')
    minimum = np.asarray(bounds[:3], dtype=np.float64)
    maximum = np.asarray(bounds[3:], dtype=np.float64)
    size = np.asarray(voxel_size, dtype=np.float64)
    source_from_anchor = np.linalg.inv(se3(anchor_from_source_matrix))
    output = np.full(source.size, float(fill_value), dtype=np.float32)
    for start in range(0, source.size, chunk_size):
        flat = np.arange(start, min(start + chunk_size, source.size))
        indices = np.column_stack(np.unravel_index(flat, grid, order='C'))
        points = transform_points(centres(indices, bounds, size), source_from_anchor)
        inside = np.all((points >= minimum) & (points < maximum), axis=1)
        lookup = np.floor((points[inside] - minimum) / size).astype(np.int64)
        output[flat[inside]] = source[tuple(lookup.T)]
    return output.reshape(grid)


def _connected_components_2d(mask: np.ndarray, min_cells: int = 2) -> list[tuple[np.ndarray, int]]:
    """Simple 8-connected 2D component centroid extractor in voxel index coordinates."""
    visited = np.zeros_like(mask, dtype=bool)
    xs, ys = np.nonzero(mask)
    components = []
    h, w = mask.shape
    for x0, y0 in zip(xs, ys):
        if visited[x0, y0]:
            continue
        q = deque([(int(x0), int(y0))])
        visited[x0, y0] = True
        pts = []
        while q:
            cx, cy = q.popleft()
            pts.append((cx, cy))
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    nx, ny = cx + dx, cy + dy
                    if 0 <= nx < h and 0 <= ny < w and mask[nx, ny] and not visited[nx, ny]:
                        visited[nx, ny] = True
                        q.append((nx, ny))
        if len(pts) >= min_cells:
            arr = np.asarray(pts, dtype=np.int64)
            components.append((arr, len(pts)))
    return components


def estimate_history_cluster_flow_bev(
    aligned_labels: np.ndarray,
    aligned_valid: np.ndarray,
    timestamps_us: tuple[int, ...],
    bounds=occupancy.BOUNDS,
    voxel_size=occupancy.VOXEL_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    """Causal BEV velocity from SE(3)-aligned history occupancy clusters (t-1 -> t).

    Returns:
      flow_bev: (2, 200, 200) float32 [vx, vy] in m/s (anchor LIDAR_TOP)
      conf_bev: (200, 200) float32 in [0, 1]
    """
    dt_01 = (timestamps_us[2] - timestamps_us[1]) * 1e-6
    dt_12 = (timestamps_us[1] - timestamps_us[0]) * 1e-6
    flow_bev = np.zeros((2, occupancy.GRID[0], occupancy.GRID[1]), dtype=np.float32)
    conf_bev = np.zeros((occupancy.GRID[0], occupancy.GRID[1]), dtype=np.float32)
    if dt_01 <= 0:
        return flow_bev, conf_bev

    bmin_xy = np.asarray(bounds[:2], dtype=np.float64)
    vsize_xy = np.asarray(voxel_size[:2], dtype=np.float64)

    for cls_id in DYNAMIC_CLASS_IDS:
        max_spd = CLASS_MAX_SPEED_MPS.get(cls_id, 25.0)
        min_cells = 1 if cls_id in (2, 6, 7) else 3

        bev_curr = ((aligned_labels[2] == cls_id) & aligned_valid[2]).any(axis=2)
        bev_prev = ((aligned_labels[1] == cls_id) & aligned_valid[1]).any(axis=2)
        bev_old = ((aligned_labels[0] == cls_id) & aligned_valid[0]).any(axis=2)
        if not bev_curr.any() or not bev_prev.any():
            continue

        comp_curr = _connected_components_2d(bev_curr, min_cells=min_cells)
        comp_prev = _connected_components_2d(bev_prev, min_cells=min_cells)
        comp_old = _connected_components_2d(bev_old, min_cells=min_cells) if bev_old.any() else []
        if not comp_curr or not comp_prev:
            continue

        prev_centres = [bmin_xy + (pts.mean(axis=0) + 0.5) * vsize_xy for pts, _ in comp_prev]
        prev_sizes = [cnt for _, cnt in comp_prev]
        old_centres = [bmin_xy + (pts.mean(axis=0) + 0.5) * vsize_xy for pts, _ in comp_old]
        old_sizes = [cnt for _, cnt in comp_old]

        max_disp = max_spd * dt_01 + 1.0
        for pts_curr, size_curr in comp_curr:
            c_curr = bmin_xy + (pts_curr.mean(axis=0) + 0.5) * vsize_xy
            best_prev = None
            best_score = 1e9
            for c_prev, size_prev in zip(prev_centres, prev_sizes):
                disp = c_curr - c_prev
                dist = float(np.linalg.norm(disp))
                if dist > max_disp:
                    continue
                size_ratio = max(size_curr, size_prev) / max(1.0, min(size_curr, size_prev))
                if size_ratio > 2.8:
                    continue
                score = dist + 0.6 * (size_ratio - 1.0)
                if score < best_score:
                    best_score = score
                    best_prev = (c_prev, size_prev)

            if best_prev is None or not old_centres or dt_12 <= 0:
                continue

            c_prev, _ = best_prev
            disp_01 = c_curr - c_prev
            dist_01 = float(np.linalg.norm(disp_01))
            # Require 3-frame trajectory consistency (t-2 -> t-1 -> t) exceeding
            # 0.5m voxel quantization jitter (>= 1.25 m total displacement over 1.0s).
            expected_old = c_prev - disp_01 * (dt_12 / dt_01)
            best_old = None
            min_old_err = 1e9
            for c_old, size_old in zip(old_centres, old_sizes):
                size_ratio_old = max(size_curr, size_old) / max(1.0, min(size_curr, size_old))
                if size_ratio_old > 3.0:
                    continue
                err = float(np.linalg.norm(c_old - expected_old))
                if err < min_old_err:
                    min_old_err = err
                    best_old = c_old

            if best_old is None or min_old_err > 1.35:
                continue

            disp_02 = c_curr - best_old
            dist_02 = float(np.linalg.norm(disp_02))
            total_dt = dt_01 + dt_12
            if dist_02 < 1.30 or dist_01 < 0.45:
                continue
            cos_sim = float(np.dot(disp_01, c_prev - best_old) / (dist_01 * max(1e-4, float(np.linalg.norm(c_prev - best_old)))))
            if cos_sim < 0.55:
                continue

            best_vel = disp_02 / total_dt
            speed = float(np.linalg.norm(best_vel))
            if speed > max_spd:
                best_vel = best_vel * (max_spd / speed)

            conf = 0.85 if min_old_err <= 0.75 else 0.68
            xs, ys = pts_curr[:, 0], pts_curr[:, 1]
            flow_bev[0, xs, ys] = float(best_vel[0])
            flow_bev[1, xs, ys] = float(best_vel[1])
            conf_bev[xs, ys] = conf

    return flow_bev, conf_bev


def extract_radar_doppler_bev(
    anchor_metadata: dict,
    input_cutoff_us: int,
    root: Path = ROOT,
    bounds=occupancy.BOUNDS,
    voxel_size=occupancy.VOXEL_SIZE,
    grid=occupancy.GRID,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract causal ego-compensated Radar Doppler velocity in anchor LIDAR_TOP BEV."""
    flow_bev = np.zeros((2, grid[0], grid[1]), dtype=np.float32)
    conf_bev = np.zeros((grid[0], grid[1]), dtype=np.float32)

    sensors = anchor_metadata.get('sensors', {})
    radar_sweeps = sensors.get('radar_sweeps', {})
    if not radar_sweeps:
        return flow_bev, conf_bev

    try:
        from nuscenes.utils.data_classes import RadarPointCloud
    except ImportError:
        return flow_bev, conf_bev

    bmin = np.asarray(bounds[:3], dtype=np.float64)
    bmax = np.asarray(bounds[3:], dtype=np.float64)
    vsize = np.asarray(voxel_size[:2], dtype=np.float64)

    vx_sum = np.zeros((grid[0], grid[1]), dtype=np.float64)
    vy_sum = np.zeros((grid[0], grid[1]), dtype=np.float64)
    w_sum = np.zeros((grid[0], grid[1]), dtype=np.float64)

    for sweeps in radar_sweeps.values():
        for record in sweeps:
            ts = int(record['timestamp_us'])
            if ts > input_cutoff_us:
                raise ValueError(f'Noncausal radar sweep {ts} > cutoff {input_cutoff_us}')
            pcd_path = resolve_repo_path(record['path'], root=root)
            pcd_key = str(pcd_path)
            pts = _RADAR_PCD_CACHE.get(pcd_key)
            if pts is None:
                if not pcd_path.is_file():
                    continue
                pts = RadarPointCloud.from_file(pcd_key).points.T.astype(np.float64)
                _RADAR_PCD_CACHE[pcd_key] = pts
            if len(pts) == 0 or not np.isfinite(pts).all():
                continue
            mat = se3(record['sensor_to_reference_lidar'])
            rot = mat[:3, :3]
            trans = mat[:3, 3]

            xyz = pts[:, :3] @ rot.T + trans
            in_box = np.all((xyz >= bmin) & (xyz < bmax), axis=1)
            if not in_box.any():
                continue
            xyz = xyz[in_box]
            velo_comp = np.column_stack([pts[in_box, 8:10], np.zeros(in_box.sum())]) @ rot.T
            age_s = max(0.0, (input_cutoff_us - ts) * 1e-6)
            weight = float(np.exp(-1.5 * age_s))

            ix = np.floor((xyz[:, 0] - bmin[0]) / vsize[0]).astype(np.int64)
            iy = np.floor((xyz[:, 1] - bmin[1]) / vsize[1]).astype(np.int64)
            # Tight 4-neighbor splat avoids bleeding road radar onto parked curb vehicles.
            for dx, dy, k_mul in ((0, 0, 1.0), (-1, 0, 0.22), (1, 0, 0.22), (0, -1, 0.22), (0, 1, 0.22)):
                kern = weight * k_mul
                nx = np.clip(ix + dx, 0, grid[0] - 1)
                ny = np.clip(iy + dy, 0, grid[1] - 1)
                np.add.at(vx_sum, (nx, ny), kern * velo_comp[:, 0])
                np.add.at(vy_sum, (nx, ny), kern * velo_comp[:, 1])
                np.add.at(w_sum, (nx, ny), kern)

    has = w_sum > 1e-6
    flow_bev[0, has] = (vx_sum[has] / w_sum[has]).astype(np.float32)
    flow_bev[1, has] = (vy_sum[has] / w_sum[has]).astype(np.float32)
    rad_spd = np.hypot(flow_bev[0], flow_bev[1])
    clutter = rad_spd < 0.85
    flow_bev[:, clutter] = 0.0
    conf_bev[has & (~clutter)] = np.clip(w_sum[has & (~clutter)] / 2.2, 0.25, 0.85).astype(np.float32)
    return flow_bev, conf_bev


class SavedDetectionVelocityIndex:
    """Optional causal CenterPoint box velocity loader for saved detection runs."""

    def __init__(self, detection_benchmark_root: Path | None, root: Path = ROOT):
        self.root = Path(root).resolve()
        self.by_token: dict[str, Path] = {}
        if detection_benchmark_root is None:
            return
        bench = Path(detection_benchmark_root).resolve()
        prog_path = bench / 'progress.json'
        if not prog_path.is_file():
            return
        prog = json.loads(prog_path.read_bytes())
        for tok, entry in prog.get('frames', {}).items():
            if entry.get('status') in ('complete', 'success') and entry.get('prediction_directory'):
                det_file = (bench / entry['prediction_directory'] / 'detections.json').resolve()
                if det_file.is_relative_to(bench) and det_file.is_file():
                    self.by_token[tok] = det_file

    def extract_bev(
        self,
        sample_token: str,
        input_cutoff_us: int,
        score_threshold: float = 0.25,
        bounds=occupancy.BOUNDS,
        voxel_size=occupancy.VOXEL_SIZE,
        grid=occupancy.GRID,
    ) -> tuple[np.ndarray, np.ndarray]:
        flow_bev = np.zeros((2, grid[0], grid[1]), dtype=np.float32)
        conf_bev = np.zeros((grid[0], grid[1]), dtype=np.float32)
        det_path = self.by_token.get(sample_token)
        if det_path is None:
            return flow_bev, conf_bev

        doc = json.loads(det_path.read_bytes())
        ref_us = int(doc['reference_timestamp_us'])
        if ref_us > input_cutoff_us:
            raise ValueError(f'Noncausal detection timestamp {ref_us} > cutoff {input_cutoff_us}')

        class_names = doc['class_names']
        bmin = np.asarray(bounds[:2], dtype=np.float64)
        vsize = np.asarray(voxel_size[:2], dtype=np.float64)
        dyn_set = set(DYNAMIC_CLASS_IDS)

        # Sort ascending by score so higher-confidence boxes take precedence.
        boxes = [b for b in doc.get('boxes', []) if float(b['score']) >= score_threshold]
        boxes.sort(key=lambda b: float(b['score']))

        for box in boxes:
            cls_name = class_names[int(box['label'])]
            occ_cls = CENTERPOINT_NAME_TO_OCC_CLASS.get(cls_name)
            if occ_cls not in dyn_set:
                continue
            cx, cy, _ = [float(v) for v in box['center']]
            dx, dy, _ = [float(v) for v in box['dimensions']]
            yaw = float(box['yaw'])
            vx, vy = [float(v) for v in box['velocity']]
            if not all(np.isfinite([cx, cy, dx, dy, yaw, vx, vy])):
                continue
            max_spd = CLASS_MAX_SPEED_MPS.get(occ_cls, 30.0)
            spd = float(np.hypot(vx, vy))
            if spd > max_spd:
                vx, vy = vx * (max_spd / spd), vy * (max_spd / spd)

            cos_y, sin_y = float(np.cos(yaw)), float(np.sin(yaw))
            rad = 0.5 * float(np.hypot(dx, dy)) + 0.35
            ix0 = max(0, int(np.floor((cx - rad - bmin[0]) / vsize[0])))
            ix1 = min(grid[0], int(np.ceil((cx + rad - bmin[0]) / vsize[0])) + 1)
            iy0 = max(0, int(np.floor((cy - rad - bmin[1]) / vsize[1])))
            iy1 = min(grid[1], int(np.ceil((cy + rad - bmin[1]) / vsize[1])) + 1)
            if ix0 >= ix1 or iy0 >= iy1:
                continue

            gx = bmin[0] + (np.arange(ix0, ix1)[:, None] + 0.5) * vsize[0] - cx
            gy = bmin[1] + (np.arange(iy0, iy1)[None, :] + 0.5) * vsize[1] - cy
            lx = gx * cos_y + gy * sin_y
            ly = -gx * sin_y + gy * cos_y
            inside = (np.abs(lx) <= 0.5 * dx + 0.25) & (np.abs(ly) <= 0.5 * dy + 0.25)
            if not inside.any():
                continue

            sub_fx = flow_bev[0, ix0:ix1, iy0:iy1]
            sub_fy = flow_bev[1, ix0:ix1, iy0:iy1]
            sub_c = conf_bev[ix0:ix1, iy0:iy1]
            sub_fx[inside] = vx
            sub_fy[inside] = vy
            sub_c[inside] = float(np.clip(box['score'], 0.25, 0.98))

        return flow_bev, conf_bev


@dataclass(frozen=True)
class CausalTemporalPrior:
    """All causal inputs and analytical priors for one 3-step history window."""
    aligned_labels: np.ndarray        # (3, 200, 200, 16) uint8
    aligned_prob: np.ndarray          # (3, 200, 200, 16) float32
    aligned_valid: np.ndarray         # (3, 200, 200, 16) bool
    rel_times_s: np.ndarray           # (3,) float32 <= 0
    fused_flow_bev: np.ndarray        # (2, 200, 200) float32 [vx, vy] m/s
    source_conf_bev: np.ndarray       # (3, 200, 200) float32 [c_box, c_radar, c_hist]
    prior_logits: np.ndarray          # (3, 200, 200, 16, 17) float32 base log-odds
    prior_flow_3d: np.ndarray         # (3, 200, 200, 16, 3) float32 m/s


def materialize_horizon_priors(
    aligned_labels: np.ndarray,
    aligned_prob: np.ndarray,
    aligned_valid: np.ndarray,
    eff_flow_bev: np.ndarray,
    horizons_us: tuple[int, ...] = HORIZONS_US,
) -> tuple[np.ndarray, np.ndarray]:
    """Materialize (prior_logits, prior_flow_3d) on-demand to keep RAM low."""
    grid = occupancy.GRID
    num_cls = len(occupancy.CLASS_NAMES)
    anchor_lbl = aligned_labels[2]
    anchor_prb = np.clip(aligned_prob[2], 1.0 / num_cls, 0.995)

    rem_prob = (1.0 - anchor_prb) / (num_cls - 1)
    base_dist = np.empty((*grid, num_cls), dtype=np.float32)
    base_dist[:] = rem_prob[..., None]
    np.put_along_axis(base_dist, anchor_lbl[..., None].astype(np.int64), anchor_prb[..., None], axis=-1)

    stat_set = list(STATIC_BACKGROUND_CLASS_IDS)
    for h_step, decay in ((1, 0.22), (0, 0.10)):
        valid_h = aligned_valid[h_step]
        lbl_h = aligned_labels[h_step]
        prb_h = np.clip(aligned_prob[h_step], 1.0 / num_cls, 0.99)
        is_stat = valid_h & np.isin(lbl_h, stat_set)
        if is_stat.any():
            xs, ys, zs = np.nonzero(is_stat)
            cls_vals = lbl_h[xs, ys, zs]
            base_dist[xs, ys, zs, cls_vals] += decay * prb_h[xs, ys, zs]

    base_dist /= base_dist.sum(axis=-1, keepdims=True)
    base_logits_t0 = np.log(np.clip(base_dist, 1e-5, 1.0)).astype(np.float32)

    dyn_mask_3d = np.isin(anchor_lbl, list(DYNAMIC_CLASS_IDS))
    speed_bev = np.hypot(eff_flow_bev[0], eff_flow_bev[1])
    # Only advect discrete occupancy voxels when displacement over 1.0-1.5s is >= 3-4 cells.
    moving_3d = dyn_mask_3d & (speed_bev[:, :, None] >= 1.65)

    vsize_xy = np.asarray(occupancy.VOXEL_SIZE[:2], dtype=np.float32)
    prior_logits_all = []
    prior_flow_all = []

    mx, my, mz = np.nonzero(moving_3d)
    mv_cls = anchor_lbl[mx, my, mz]
    mv_prb = anchor_prb[mx, my, mz]
    mv_vx = eff_flow_bev[0, mx, my]
    mv_vy = eff_flow_bev[1, mx, my]

    from tools.forecasting.gaussian_splat import (
        extract_moving_gaussians,
        splat_gaussians_to_horizon,
    )
    gaussians = extract_moving_gaussians(anchor_lbl, anchor_prb, eff_flow_bev, min_speed_mps=1.55)

    for h_us in horizons_us:
        dt_s = float(h_us) * 1e-6
        logits_h = base_logits_t0.copy()
        flow_3d_h = np.zeros((*grid, 3), dtype=np.float32)

        if dyn_mask_3d.any():
            dx, dy, dz = np.nonzero(dyn_mask_3d)
            flow_3d_h[dx, dy, dz, 0] = eff_flow_bev[0, dx, dy]
            flow_3d_h[dx, dy, dz, 1] = eff_flow_bev[1, dx, dy]

        if len(mx) > 0:
            shift_x = np.rint((mv_vx * dt_s) / vsize_xy[0]).astype(np.int64)
            shift_y = np.rint((mv_vy * dt_s) / vsize_xy[1]).astype(np.int64)
            moved = (shift_x != 0) | (shift_y != 0)
            if moved.any():
                ox, oy, oz = mx[moved], my[moved], mz[moved]
                logits_h[ox, oy, oz, mv_cls[moved]] -= 2.2
                logits_h[ox, oy, oz, 0] += 1.6
                flow_3d_h[ox, oy, oz] = 0.0

                nx = ox + shift_x[moved]
                ny = oy + shift_y[moved]
                inside = (nx >= 0) & (nx < grid[0]) & (ny >= 0) & (ny < grid[1])
                if inside.any():
                    tx, ty, tz = nx[inside], ny[inside], oz[inside]
                    t_cls = mv_cls[moved][inside]
                    t_boost = 2.4 * mv_prb[moved][inside]
                    np.maximum.at(
                        logits_h,
                        (tx, ty, tz, t_cls),
                        logits_h[tx, ty, tz, 0] + t_boost,
                    )
                    flow_3d_h[tx, ty, tz, 0] = mv_vx[moved][inside]
                    flow_3d_h[tx, ty, tz, 1] = mv_vy[moved][inside]

        # Continuous 3D Gaussian superposition smooths sub-voxel motion & uncertainty growth.
        splat_gaussians_to_horizon(gaussians, dt_s, logits_h, flow_3d_h)

        prior_logits_all.append(logits_h)
        prior_flow_all.append(flow_3d_h)

    return np.stack(prior_logits_all, axis=0), np.stack(prior_flow_all, axis=0)


def build_causal_prior(
    aligned_labels: np.ndarray,
    aligned_prob: np.ndarray,
    aligned_valid: np.ndarray,
    timestamps_us: tuple[int, ...],
    input_cutoff_us: int,
    anchor_metadata: dict | None = None,
    detection_index: SavedDetectionVelocityIndex | None = None,
    root: Path = ROOT,
    horizons_us: tuple[int, ...] = HORIZONS_US,
    materialize_3d: bool = True,
) -> CausalTemporalPrior:
    """Fuse SE(3) decay prior (Alg 2A) with Box + Radar + History motion (Alg 2C)."""
    if timestamps_us[-1] != input_cutoff_us or any(t > input_cutoff_us for t in timestamps_us):
        raise ValueError('Noncausal history timestamp exceeds anchor input cutoff')

    hist_flow, hist_conf = estimate_history_cluster_flow_bev(
        aligned_labels, aligned_valid, timestamps_us
    )
    if anchor_metadata is not None:
        rad_flow, rad_conf = extract_radar_doppler_bev(anchor_metadata, input_cutoff_us, root=root)
    else:
        rad_flow = np.zeros_like(hist_flow)
        rad_conf = np.zeros_like(hist_conf)

    sample_tok = anchor_metadata['sample_token'] if anchor_metadata else ''
    if detection_index is not None and sample_tok:
        box_flow, box_conf = detection_index.extract_bev(sample_tok, input_cutoff_us)
    else:
        box_flow = np.zeros_like(hist_flow)
        box_conf = np.zeros_like(hist_conf)

    # Multi-Source Motion Consensus Gate (Box + Radar Doppler + 3-Frame History):
    # Suppress single-sensor stationary jitter on parked vehicles while preserving
    # confirmed moving urban traffic.
    spd_box = np.hypot(box_flow[0], box_flow[1])
    spd_rad = np.hypot(rad_flow[0], rad_flow[1])
    spd_hist = np.hypot(hist_flow[0], hist_flow[1])

    act_box = (box_conf >= 0.38) & (spd_box >= 0.90)
    act_rad = (rad_conf >= 0.30) & (spd_rad >= 0.90)
    act_hist = (hist_conf >= 0.60) & (spd_hist >= 1.25)

    def _agree(fa, sa, fb, sb):
        dot = fa[0] * fb[0] + fa[1] * fb[1]
        return dot >= 0.35 * np.maximum(1e-4, sa * sb)

    consensus_2of3 = (
        (act_box & act_rad & _agree(box_flow, spd_box, rad_flow, spd_rad))
        | (act_box & act_hist & _agree(box_flow, spd_box, hist_flow, spd_hist))
        | (act_rad & act_hist & _agree(rad_flow, spd_rad, hist_flow, spd_hist))
    )
    strong_box = (box_conf >= 0.55) & (spd_box >= 1.55)
    strong_hist = (hist_conf >= 0.80) & (spd_hist >= 1.75)

    w_box = np.where(act_box, 1.7 * box_conf, 0.0)
    w_rad = np.where(act_rad, 1.0 * rad_conf, 0.0)
    w_hist = np.where(act_hist, 1.1 * hist_conf, 0.0)
    denom = w_box + w_rad + w_hist
    confirmed = (consensus_2of3 | strong_box | strong_hist) & (denom > 1e-5)

    fused_flow = np.zeros_like(hist_flow)
    # Full confidence under 2-source consensus or clean 3-frame linear track; mild
    # shrinkage (0.85) on uncorroborated single-source box velocity.
    gain = np.where(consensus_2of3 | strong_hist, 1.0, 0.85).astype(np.float32)
    for axis in (0, 1):
        num = w_box * box_flow[axis] + w_rad * rad_flow[axis] + w_hist * hist_flow[axis]
        fused_flow[axis, confirmed] = gain[confirmed] * (num[confirmed] / denom[confirmed]).astype(np.float32)

    anchor_lbl = aligned_labels[2]
    dyn_mask_3d = np.isin(anchor_lbl, list(DYNAMIC_CLASS_IDS))
    dyn_bev = dyn_mask_3d.any(axis=2) | ((box_conf >= 0.55) & confirmed)
    eff_flow_bev = np.where(dyn_bev[None], fused_flow, 0.0).astype(np.float32)

    if materialize_3d:
        prior_logits, prior_flow_3d = materialize_horizon_priors(
            aligned_labels, aligned_prob, aligned_valid, eff_flow_bev, horizons_us=horizons_us
        )
    else:
        prior_logits = np.empty((0,), dtype=np.float32)
        prior_flow_3d = np.empty((0,), dtype=np.float32)

    rel_times = np.array([(t - input_cutoff_us) * 1e-6 for t in timestamps_us], dtype=np.float32)
    source_conf = np.stack([box_conf, rad_conf, hist_conf], axis=0).astype(np.float32)

    return CausalTemporalPrior(
        aligned_labels=aligned_labels.astype(np.uint8),
        aligned_prob=aligned_prob.astype(np.float32),
        aligned_valid=aligned_valid.astype(bool),
        rel_times_s=rel_times,
        fused_flow_bev=eff_flow_bev,
        source_conf_bev=source_conf,
        prior_logits=prior_logits,
        prior_flow_3d=prior_flow_3d,
    )
