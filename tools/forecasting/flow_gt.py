"""Deterministic offline 3D occupancy flow GT and EPE/ADE/FDE evaluator.

Strictly separated from model inputs: future annotations and ego poses are
accessed ONLY for offline supervision and evaluation, never by predictors.
All vectors are expressed in native LIDAR_TOP coordinates at anchor t_0 (m, m/s).
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np

from tools import evaluate_occupancy as occupancy
from tools.forecasting.geometry import anchor_from_source, centres, se3

ROOT = Path(__file__).resolve().parents[2]
WSL_CANONICAL_PREFIX = '/mnt/d/New folder/OCCFusion/'

# SurroundOcc 17-class indices (0 = free, 1..16 = semantic, 255 = ignore).
DYNAMIC_CLASS_IDS = (2, 3, 4, 5, 6, 7, 9, 10)
MOVABLE_STATIC_CLASS_IDS = (1, 8)
STATIC_BACKGROUND_CLASS_IDS = (11, 12, 13, 14, 15, 16)

CATEGORY_TO_CLASS_ID = {
    'movable_object.barrier': 1,
    'vehicle.bicycle': 2,
    'vehicle.bus.bendy': 3,
    'vehicle.bus.rigid': 3,
    'vehicle.car': 4,
    'vehicle.emergency.ambulance': 4,
    'vehicle.emergency.police': 4,
    'vehicle.construction': 5,
    'vehicle.motorcycle': 6,
    'human.pedestrian.adult': 7,
    'human.pedestrian.child': 7,
    'human.pedestrian.wheelchair': 7,
    'human.pedestrian.stroller': 7,
    'human.pedestrian.personal_mobility': 7,
    'human.pedestrian.police_officer': 7,
    'human.pedestrian.construction_worker': 7,
    'movable_object.trafficcone': 8,
    'vehicle.trailer': 9,
    'vehicle.truck': 10,
}


_RESOLVED_ROOT_CACHE: dict[str, Path] = {}
_RESOLVED_PATH_CACHE: dict[tuple[str, str], Path] = {}


def resolve_repo_path(raw_path: str | Path, root: Path = ROOT) -> Path:
    """Resolve WSL or host paths safely while caching DrvFS metadata lookups."""
    root_key = str(root)
    root_resolved = _RESOLVED_ROOT_CACHE.get(root_key)
    if root_resolved is None:
        root_resolved = Path(root).resolve()
        _RESOLVED_ROOT_CACHE[root_key] = root_resolved

    text = str(raw_path)
    cache_key = (root_key, text)
    cached = _RESOLVED_PATH_CACHE.get(cache_key)
    if cached is not None:
        return cached

    normalized = text.replace('\\', '/')
    if normalized.startswith(WSL_CANONICAL_PREFIX):
        rel = normalized[len(WSL_CANONICAL_PREFIX):]
        candidate = (root_resolved / rel).resolve()
    else:
        path = Path(text)
        candidate = path.resolve() if path.is_absolute() else (root_resolved / path).resolve()
    if not candidate.is_relative_to(root_resolved):
        raise ValueError(f'Path escapes repository root: {raw_path}')
    _RESOLVED_PATH_CACHE[cache_key] = candidate
    return candidate


def quat_to_matrix(q) -> np.ndarray:
    """Convert [w, x, y, z] quaternion to a validated 3x3 rotation matrix."""
    w, x, y, z = [float(v) for v in q]
    norm = np.sqrt(w * w + x * x + y * y + z * z)
    if not np.isfinite(norm) or norm <= 0:
        raise ValueError(f'Invalid quaternion: {q!r}')
    w, x, y, z = w / norm, x / norm, y / norm, z / norm
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)


def pose_se3(translation, rotation_wxyz) -> np.ndarray:
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = quat_to_matrix(rotation_wxyz)
    mat[:3, 3] = np.asarray(translation, dtype=np.float64)
    return se3(mat)


@dataclass(frozen=True)
class OrientedBox3D:
    """nuScenes 3D box transformed into anchor LIDAR_TOP coordinates.

    nuScenes size is [width, length, height]; local +X is forward (length),
    local +Y is left (width), local +Z is up (height).
    """
    instance_token: str
    class_id: int
    center: np.ndarray        # (3,) float64 in anchor LIDAR_TOP
    size_wlh: np.ndarray      # (3,) float64 [width, length, height]
    rotation: np.ndarray      # (3, 3) float64 box_to_anchor

    @property
    def half_extents_xyz(self) -> np.ndarray:
        w, l, h = self.size_wlh
        return np.array([0.5 * l, 0.5 * w, 0.5 * h], dtype=np.float64)

    def contains_points(self, points_xyz: np.ndarray, margin: float = 0.25) -> np.ndarray:
        local = (points_xyz - self.center) @ self.rotation
        limit = self.half_extents_xyz + float(margin)
        return np.all(np.abs(local) <= limit, axis=-1)


@dataclass(frozen=True)
class HorizonFlowTarget:
    horizon_us: int
    dt_step_s: float
    flow_mps: np.ndarray             # (200, 200, 16, 3) float32 in anchor LIDAR_TOP
    dynamic_valid: np.ndarray        # (200, 200, 16) bool
    static_valid: np.ndarray         # (200, 200, 16) bool
    matched_dynamic_instances: int

    @property
    def valid(self) -> np.ndarray:
        return self.dynamic_valid | self.static_valid


@dataclass(frozen=True)
class DynamicTrackGT:
    instance_token: str
    class_id: int
    anchor_center: np.ndarray        # (3,) float64 in anchor LIDAR_TOP
    size_wlh: np.ndarray             # (3,) float64
    anchor_rotation: np.ndarray      # (3, 3) float64
    future_centers: np.ndarray       # (3, 3) float64 at +0.5s, +1.0s, +1.5s
    step_dt_s: np.ndarray            # (3,) float64


class AnnotationFlowIndex:
    """Pure JSON + NumPy nuScenes annotation/pose reader for deterministic GT flow."""

    def __init__(self, data_root: Path, version: str = 'v1.0-mini'):
        base = Path(data_root).resolve() / version
        samples = json.loads((base / 'sample.json').read_bytes())
        sample_data = json.loads((base / 'sample_data.json').read_bytes())
        calibrated = {c['token']: c for c in json.loads((base / 'calibrated_sensor.json').read_bytes())}
        ego_poses = {e['token']: e for e in json.loads((base / 'ego_pose.json').read_bytes())}
        sensors = {s['token']: s['channel'] for s in json.loads((base / 'sensor.json').read_bytes())}
        categories = {c['token']: c['name'] for c in json.loads((base / 'category.json').read_bytes())}
        instances = {
            i['token']: categories[i['category_token']]
            for i in json.loads((base / 'instance.json').read_bytes())
        }
        annotations = json.loads((base / 'sample_annotation.json').read_bytes())

        self.samples = {s['token']: s for s in samples}
        self.lidar_by_sample = {}
        for sd in sample_data:
            if not sd['is_key_frame']:
                continue
            cal = calibrated[sd['calibrated_sensor_token']]
            if sensors[cal['sensor_token']] == 'LIDAR_TOP':
                self.lidar_by_sample[sd['sample_token']] = (sd, cal, ego_poses[sd['ego_pose_token']])

        self.annotations_by_sample: dict[str, dict[str, dict]] = {s['token']: {} for s in samples}
        for ann in annotations:
            cat_name = instances.get(ann['instance_token'])
            class_id = CATEGORY_TO_CLASS_ID.get(cat_name)
            if class_id is None:
                continue
            sample_tok = ann['sample_token']
            if sample_tok in self.annotations_by_sample:
                self.annotations_by_sample[sample_tok][ann['instance_token']] = dict(
                    instance_token=ann['instance_token'],
                    class_id=class_id,
                    translation=np.asarray(ann['translation'], dtype=np.float64),
                    size_wlh=np.asarray(ann['size'], dtype=np.float64),
                    rotation=quat_to_matrix(ann['rotation']),
                    num_pts=int(ann.get('num_lidar_pts', 0)) + int(ann.get('num_radar_pts', 0)),
                )

        # Precompute voxel centre grid once (200, 200, 16, 3) for fast OBB slicing.
        grid = occupancy.GRID
        idx = np.stack(np.meshgrid(
            np.arange(grid[0]), np.arange(grid[1]), np.arange(grid[2]), indexing='ij'
        ), axis=-1)
        self.voxel_centres = centres(idx.reshape(-1, 3)).reshape(*grid, 3)

    def global_from_lidar(self, sample_token: str) -> np.ndarray:
        sd, cal, ego = self.lidar_by_sample[sample_token]
        return se3(pose_se3(ego['translation'], ego['rotation']) @
                   pose_se3(cal['translation'], cal['rotation']))

    def lidar_timestamp_us(self, sample_token: str) -> int:
        return int(self.lidar_by_sample[sample_token][0]['timestamp'])

    def boxes_in_anchor(self, sample_token: str, anchor_from_global: np.ndarray) -> dict[str, OrientedBox3D]:
        rot_ag = anchor_from_global[:3, :3]
        trans_ag = anchor_from_global[:3, 3]
        out = {}
        for inst_tok, ann in self.annotations_by_sample.get(sample_token, {}).items():
            center_anc = rot_ag @ ann['translation'] + trans_ag
            rot_anc = rot_ag @ ann['rotation']
            out[inst_tok] = OrientedBox3D(
                instance_token=inst_tok,
                class_id=ann['class_id'],
                center=center_anc,
                size_wlh=ann['size_wlh'],
                rotation=rot_anc,
            )
        return out


def _box_aabb_slices(box: OrientedBox3D, margin: float = 0.35,
                     bounds=occupancy.BOUNDS, voxel_size=occupancy.VOXEL_SIZE,
                     grid=occupancy.GRID):
    """Fast conservative AABB index bounds around an OBB to avoid full-grid scans."""
    corners_local = np.array([
        [sx, sy, sz]
        for sx in (-1.0, 1.0)
        for sy in (-1.0, 1.0)
        for sz in (-1.0, 1.0)
    ], dtype=np.float64) * (box.half_extents_xyz + margin)
    corners_anc = corners_local @ box.rotation.T + box.center
    bmin = np.asarray(bounds[:3], dtype=np.float64)
    vsize = np.asarray(voxel_size, dtype=np.float64)
    lo = np.maximum(0, np.floor((corners_anc.min(axis=0) - bmin) / vsize).astype(int))
    hi = np.minimum(np.asarray(grid, dtype=int),
                    np.ceil((corners_anc.max(axis=0) - bmin) / vsize).astype(int) + 1)
    if np.any(lo >= hi):
        return None
    return slice(lo[0], hi[0]), slice(lo[1], hi[1]), slice(lo[2], hi[2])


def build_window_flow_targets(
    index: AnnotationFlowIndex,
    anchor_token: str,
    future_tokens: list[str] | tuple[str, ...],
    warped_targets: list,
    nominal_horizons_us: tuple[int, ...] = (500_000, 1_000_000, 1_500_000),
) -> tuple[list[HorizonFlowTarget], list[DynamicTrackGT]]:
    """Build deterministic 3D voxel flow targets and object tracks in anchor LIDAR_TOP."""
    if len(future_tokens) != 3 or len(warped_targets) != 3:
        raise ValueError('Expected 3 future tokens and 3 warped occupancy targets')

    global_anchor = index.global_from_lidar(anchor_token)
    anchor_from_global = se3(np.linalg.inv(global_anchor))

    chain_tokens = [anchor_token, *future_tokens]
    chain_times_us = [index.lidar_timestamp_us(tok) for tok in chain_tokens]
    chain_boxes = [index.boxes_in_anchor(tok, anchor_from_global) for tok in chain_tokens]

    grid = occupancy.GRID
    dyn_set = set(DYNAMIC_CLASS_IDS)
    stat_set = set(STATIC_BACKGROUND_CLASS_IDS)

    horizon_targets: list[HorizonFlowTarget] = []
    for h_idx, h_us in enumerate(nominal_horizons_us):
        dt_s = (chain_times_us[h_idx + 1] - chain_times_us[h_idx]) * 1e-6
        if dt_s <= 0:
            raise ValueError(f'Non-increasing future timestamps: {chain_times_us}')

        target = warped_targets[h_idx]
        t_labels = target.labels
        t_valid = target.valid

        flow = np.zeros((*grid, 3), dtype=np.float32)
        dyn_valid = np.zeros(grid, dtype=bool)
        any_box_mask = np.zeros(grid, dtype=bool)

        prev_boxes = chain_boxes[h_idx]
        curr_boxes = chain_boxes[h_idx + 1]
        matched_count = 0

        for inst_tok, box_curr in curr_boxes.items():
            sl = _box_aabb_slices(box_curr, margin=0.35)
            if sl is None:
                continue
            sub_pts = index.voxel_centres[sl]
            inside = box_curr.contains_points(sub_pts, margin=0.25)
            if not inside.any():
                continue
            any_box_mask[sl] |= inside

            if box_curr.class_id not in dyn_set or inst_tok not in prev_boxes:
                continue

            box_prev = prev_boxes[inst_tok]
            sub_valid = t_valid[sl] & inside & np.isin(t_labels[sl], list(dyn_set))
            if not sub_valid.any():
                continue

            matched_count += 1
            pts_curr = sub_pts[sub_valid]
            # Exact rigid SE(3) point velocity from t_{h-1} to t_h in anchor LIDAR_TOP.
            rel_local = (pts_curr - box_curr.center) @ box_curr.rotation
            pts_prev = rel_local @ box_prev.rotation.T + box_prev.center
            vel = ((pts_curr - pts_prev) / dt_s).astype(np.float32)

            sub_flow = flow[sl]
            sub_dyn = dyn_valid[sl]
            sub_flow[sub_valid] = vel
            sub_dyn[sub_valid] = True
            flow[sl] = sub_flow
            dyn_valid[sl] = sub_dyn

        stat_valid = t_valid & np.isin(t_labels, list(stat_set)) & (~any_box_mask)
        horizon_targets.append(HorizonFlowTarget(
            horizon_us=int(h_us),
            dt_step_s=float(dt_s),
            flow_mps=flow,
            dynamic_valid=dyn_valid,
            static_valid=stat_valid,
            matched_dynamic_instances=matched_count,
        ))

    # Build multi-step dynamic tracks present across anchor and all 3 future frames.
    tracks: list[DynamicTrackGT] = []
    bmin = np.asarray(occupancy.BOUNDS[:3], dtype=np.float64)
    bmax = np.asarray(occupancy.BOUNDS[3:], dtype=np.float64)
    step_dts = np.array([
        (chain_times_us[i + 1] - chain_times_us[i]) * 1e-6 for i in range(3)
    ], dtype=np.float64)

    for inst_tok, box0 in sorted(chain_boxes[0].items()):
        if box0.class_id not in dyn_set:
            continue
        if not all(inst_tok in chain_boxes[k] for k in (1, 2, 3)):
            continue
        if not np.all((box0.center >= bmin) & (box0.center < bmax)):
            continue
        fut_centers = np.stack([chain_boxes[k][inst_tok].center for k in (1, 2, 3)], axis=0)
        tracks.append(DynamicTrackGT(
            instance_token=inst_tok,
            class_id=box0.class_id,
            anchor_center=box0.center,
            size_wlh=box0.size_wlh,
            anchor_rotation=box0.rotation,
            future_centers=fut_centers,
            step_dt_s=step_dts,
        ))

    return horizon_targets, tracks


def rollout_track_from_flow(
    pred_flow_horizons: np.ndarray,
    track: DynamicTrackGT,
    pred_occ_horizons: np.ndarray | None = None,
    bounds=occupancy.BOUNDS,
    voxel_size=occupancy.VOXEL_SIZE,
    grid=occupancy.GRID,
) -> np.ndarray:
    """Integrate predicted 3D voxel flow from anchor box center over 3 steps.

    Pools center-of-mass velocity across predicted dynamic voxels inside the
    object's 3D footprint (or full box volume mean if none), avoiding max-outlier
    bias on parked vehicles.
    """
    bmin = np.asarray(bounds[:3], dtype=np.float64)
    vsize = np.asarray(voxel_size, dtype=np.float64)
    grid_arr = np.asarray(grid, dtype=int)
    dyn_ids = list(DYNAMIC_CLASS_IDS)

    curr_center = track.anchor_center.copy()
    pred_centers = []
    half_xyz = np.maximum(0.75, 0.5 * np.array([track.size_wlh[1], track.size_wlh[0], track.size_wlh[2]]))

    for h_idx in range(3):
        flow_h = pred_flow_horizons[h_idx]
        lo = np.maximum(0, np.floor((curr_center - half_xyz - bmin) / vsize).astype(int))
        hi = np.minimum(grid_arr, np.ceil((curr_center + half_xyz - bmin) / vsize).astype(int) + 1)
        if np.all(lo < hi):
            patch = flow_h[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
            if pred_occ_horizons is not None:
                occ_patch = pred_occ_horizons[h_idx, lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
                dyn_vox = np.isin(occ_patch, dyn_ids)
                if dyn_vox.any():
                    vel = patch[dyn_vox].mean(axis=0).astype(np.float64)
                else:
                    vel = patch.reshape(-1, 3).mean(axis=0).astype(np.float64)
            else:
                vel = patch.reshape(-1, 3).mean(axis=0).astype(np.float64)
        else:
            vel = np.zeros(3, dtype=np.float64)
        curr_center = curr_center + vel * float(track.step_dt_s[h_idx])
        pred_centers.append(curr_center.copy())
    return np.stack(pred_centers, axis=0)


class FlowMetricsAccumulator:
    """Exact pooled EPE, ADE, and FDE accumulation (overall + moving vs stationary)."""

    def __init__(self, horizons_us: tuple[int, ...] = (500_000, 1_000_000, 1_500_000),
                 moving_threshold_mps: float = 0.5):
        self.horizons_us = tuple(horizons_us)
        self.moving_threshold_mps = float(moving_threshold_mps)
        self.dyn_epe_sum = {h: 0.0 for h in self.horizons_us}
        self.dyn_epe_bev_sum = {h: 0.0 for h in self.horizons_us}
        self.dyn_count = {h: 0 for h in self.horizons_us}
        self.mov_epe_sum = {h: 0.0 for h in self.horizons_us}
        self.mov_count = {h: 0 for h in self.horizons_us}
        self.park_epe_sum = {h: 0.0 for h in self.horizons_us}
        self.park_count = {h: 0 for h in self.horizons_us}
        self.stat_epe_sum = {h: 0.0 for h in self.horizons_us}
        self.stat_count = {h: 0 for h in self.horizons_us}
        self.track_disp_errors: list[np.ndarray] = []
        self.moving_track_disp_errors: list[np.ndarray] = []
        self.stationary_track_disp_errors: list[np.ndarray] = []

    def update(
        self,
        pred_flow_horizons: np.ndarray,
        flow_targets: list[HorizonFlowTarget],
        tracks: list[DynamicTrackGT],
        pred_occ_horizons: np.ndarray | None = None,
    ) -> dict:
        pred = np.asarray(pred_flow_horizons, dtype=np.float32)
        if pred.shape != (len(self.horizons_us), *occupancy.GRID, 3) or not np.isfinite(pred).all():
            raise ValueError(f'Invalid predicted flow array shape/values: {pred.shape}')

        window_horizons = []
        for h_idx, (h_us, target) in enumerate(zip(self.horizons_us, flow_targets)):
            diff = pred[h_idx] - target.flow_mps
            epe_3d = np.linalg.norm(diff, axis=-1)
            epe_2d = np.linalg.norm(diff[..., :2], axis=-1)
            gt_speed = np.linalg.norm(target.flow_mps, axis=-1)

            d_mask = target.dynamic_valid
            mov_mask = d_mask & (gt_speed >= self.moving_threshold_mps)
            park_mask = d_mask & (gt_speed < self.moving_threshold_mps)
            s_mask = target.static_valid

            d_cnt = int(d_mask.sum())
            m_cnt = int(mov_mask.sum())
            p_cnt = int(park_mask.sum())
            s_cnt = int(s_mask.sum())

            d_sum = float(epe_3d[d_mask].sum()) if d_cnt else 0.0
            d_bev_sum = float(epe_2d[d_mask].sum()) if d_cnt else 0.0
            m_sum = float(epe_3d[mov_mask].sum()) if m_cnt else 0.0
            p_sum = float(epe_3d[park_mask].sum()) if p_cnt else 0.0
            s_sum = float(epe_3d[s_mask].sum()) if s_cnt else 0.0

            self.dyn_epe_sum[h_us] += d_sum
            self.dyn_epe_bev_sum[h_us] += d_bev_sum
            self.dyn_count[h_us] += d_cnt
            self.mov_epe_sum[h_us] += m_sum
            self.mov_count[h_us] += m_cnt
            self.park_epe_sum[h_us] += p_sum
            self.park_count[h_us] += p_cnt
            self.stat_epe_sum[h_us] += s_sum
            self.stat_count[h_us] += s_cnt

            window_horizons.append(dict(
                horizon_us=h_us,
                dynamic_voxel_count=d_cnt,
                moving_voxel_count=m_cnt,
                stationary_dynamic_voxel_count=p_cnt,
                static_voxel_count=s_cnt,
                dynamic_epe_mps=(d_sum / d_cnt) if d_cnt else None,
                moving_epe_mps=(m_sum / m_cnt) if m_cnt else None,
                stationary_dynamic_epe_mps=(p_sum / p_cnt) if p_cnt else None,
                dynamic_epe_bev_mps=(d_bev_sum / d_cnt) if d_cnt else None,
                static_epe_mps=(s_sum / s_cnt) if s_cnt else None,
            ))

        win_ade = []
        for tr in tracks:
            pred_traj = rollout_track_from_flow(pred, tr, pred_occ_horizons=pred_occ_horizons)
            errs = np.linalg.norm(pred_traj - tr.future_centers, axis=-1)
            self.track_disp_errors.append(errs)
            win_ade.append(errs)
            total_gt_disp = float(np.linalg.norm(tr.future_centers[-1] - tr.anchor_center))
            total_dt = float(tr.step_dt_s.sum())
            mean_gt_spd = total_gt_disp / max(1e-3, total_dt)
            if mean_gt_spd >= self.moving_threshold_mps:
                self.moving_track_disp_errors.append(errs)
            else:
                self.stationary_track_disp_errors.append(errs)

        return dict(
            horizons=window_horizons,
            track_count=len(tracks),
            window_ade_m=float(np.mean(win_ade)) if win_ade else None,
            window_fde_m=float(np.mean([e[-1] for e in win_ade])) if win_ade else None,
        )

    def summarize(self) -> dict:
        by_horizon = []
        total_dyn_sum = 0.0
        total_dyn_bev_sum = 0.0
        total_dyn_cnt = 0
        total_mov_sum = 0.0
        total_mov_cnt = 0
        total_park_sum = 0.0
        total_park_cnt = 0
        total_stat_sum = 0.0
        total_stat_cnt = 0

        for h_us in self.horizons_us:
            dc = self.dyn_count[h_us]
            mc = self.mov_count[h_us]
            pc = self.park_count[h_us]
            sc = self.stat_count[h_us]
            ds = self.dyn_epe_sum[h_us]
            dbs = self.dyn_epe_bev_sum[h_us]
            ms = self.mov_epe_sum[h_us]
            ps = self.park_epe_sum[h_us]
            ss = self.stat_epe_sum[h_us]
            tot_c = dc + sc
            total_dyn_sum += ds
            total_dyn_bev_sum += dbs
            total_dyn_cnt += dc
            total_mov_sum += ms
            total_mov_cnt += mc
            total_park_sum += ps
            total_park_cnt += pc
            total_stat_sum += ss
            total_stat_cnt += sc
            by_horizon.append(dict(
                horizon_us=h_us,
                dynamic_voxel_count=dc,
                moving_voxel_count=mc,
                stationary_dynamic_voxel_count=pc,
                static_voxel_count=sc,
                total_valid_flow_voxels=tot_c,
                dynamic_epe_mps=(ds / dc) if dc else None,
                moving_epe_mps=(ms / mc) if mc else None,
                stationary_dynamic_epe_mps=(ps / pc) if pc else None,
                dynamic_epe_bev_mps=(dbs / dc) if dc else None,
                static_epe_mps=(ss / sc) if sc else None,
                overall_epe_mps=((ds + ss) / tot_c) if tot_c else None,
            ))

        def _traj_stats(arr_list):
            if not arr_list:
                return None, None, [None, None, None]
            st = np.stack(arr_list, axis=0)
            return float(st.mean()), float(st[:, -1].mean()), [float(st[:, i].mean()) for i in range(3)]

        ade, fde, per_step_de = _traj_stats(self.track_disp_errors)
        mov_ade, mov_fde, _ = _traj_stats(self.moving_track_disp_errors)
        stat_ade, stat_fde, _ = _traj_stats(self.stationary_track_disp_errors)

        tot_all = total_dyn_cnt + total_stat_cnt
        return dict(
            unit_flow='m/s in anchor native LIDAR_TOP',
            unit_trajectory='metres in anchor native LIDAR_TOP',
            moving_speed_threshold_mps=self.moving_threshold_mps,
            by_horizon=by_horizon,
            pooled_dynamic_voxel_count=total_dyn_cnt,
            pooled_moving_voxel_count=total_mov_cnt,
            pooled_stationary_dynamic_voxel_count=total_park_cnt,
            pooled_static_voxel_count=total_stat_cnt,
            pooled_dynamic_epe_mps=(total_dyn_sum / total_dyn_cnt) if total_dyn_cnt else None,
            pooled_moving_epe_mps=(total_mov_sum / total_mov_cnt) if total_mov_cnt else None,
            pooled_stationary_dynamic_epe_mps=(total_park_sum / total_park_cnt) if total_park_cnt else None,
            pooled_dynamic_epe_bev_mps=(total_dyn_bev_sum / total_dyn_cnt) if total_dyn_cnt else None,
            pooled_static_epe_mps=(total_stat_sum / total_stat_cnt) if total_stat_cnt else None,
            pooled_overall_epe_mps=((total_dyn_sum + total_stat_sum) / tot_all) if tot_all else None,
            trajectory_track_count=len(self.track_disp_errors),
            moving_track_count=len(self.moving_track_disp_errors),
            stationary_track_count=len(self.stationary_track_disp_errors),
            ADE_m=ade,
            FDE_m=fde,
            moving_ADE_m=mov_ade,
            moving_FDE_m=mov_fde,
            stationary_ADE_m=stat_ade,
            stationary_FDE_m=stat_fde,
            displacement_error_by_horizon_m=per_step_de,
        )
