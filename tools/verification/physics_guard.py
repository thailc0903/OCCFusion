"""5-Check Deterministic Physics & Geometry Guard (100% CPU, separated from AI).

Never mutates raw AI predictions. Produces explicit verification flags & counts:
  3A: 3D LiDAR Ray-Casting Free-Space Check (detects ghost obstacles / rain clutter)
  3B: Ground-Plane & Floating-Artifact Check (detects unsupported floating clutter)
  3C: Cross-Modal Consistency Check (Occupancy <-> CenterPoint 3D Boxes)
  3D: Kinematic Speed Bounds & Static-Zero-Flow Feasibility Check
  3E: Online Extrinsic Calibration Drift Detector (LiDAR Depth-Edge <-> Camera Edge)
"""
from __future__ import annotations

from pathlib import Path
import numpy as np

from tools import evaluate_occupancy as occupancy
from tools.forecasting.flow_gt import DYNAMIC_CLASS_IDS, STATIC_BACKGROUND_CLASS_IDS
from tools.forecasting.kinematic_priors import (
    CENTERPOINT_NAME_TO_OCC_CLASS,
    CLASS_MAX_SPEED_MPS,
)


def ray_casting_free_space_check(
    occ_labels: np.ndarray,
    lidar_points_xyz: np.ndarray,
    bounds=occupancy.BOUNDS,
    voxel_size=occupancy.VOXEL_SIZE,
    grid=occupancy.GRID,
    safety_margin_m: float = 0.85,
    max_rays: int = 12000,
    step_m: float = 0.5,
) -> dict:
    """Alg 3A: March along real LiDAR rays; occupied voxels strictly before hit = ghost."""
    pts = np.asarray(lidar_points_xyz, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] < 3 or len(pts) == 0:
        return dict(status='skipped_no_lidar', ray_count=0, violation_voxels=0, violation_rate=0.0)

    pts = pts[:, :3]
    ranges = np.linalg.norm(pts, axis=1)
    valid_r = (ranges >= 2.5) & (ranges <= 48.0)
    pts = pts[valid_r]
    ranges = ranges[valid_r]
    if len(pts) == 0:
        return dict(status='skipped_no_valid_rays', ray_count=0, violation_voxels=0, violation_rate=0.0)

    if len(pts) > max_rays:
        stride = max(1, len(pts) // max_rays)
        pts = pts[::stride][:max_rays]
        ranges = ranges[::stride][:max_rays]

    bmin = np.asarray(bounds[:3], dtype=np.float32)
    bmax = np.asarray(bounds[3:], dtype=np.float32)
    vsize = np.asarray(voxel_size, dtype=np.float32)
    gx, gy, gz = grid

    dirs = pts / ranges[:, None]
    clear_dist = np.maximum(0.0, ranges - float(safety_margin_m))
    # Sample fractions along each ray strictly before the physical return.
    num_steps = 18
    fracs = np.linspace(0.12, 0.96, num_steps, dtype=np.float32)[None, :, None]  # (1, S, 1)
    sample_pts = dirs[:, None, :] * (clear_dist[:, None, None] * fracs)          # (R, S, 3)
    flat_pts = sample_pts.reshape(-1, 3)

    inside = np.all((flat_pts >= bmin) & (flat_pts < bmax), axis=1)
    flat_pts = flat_pts[inside]
    idx = np.floor((flat_pts - bmin) / vsize).astype(np.int64)
    ix = np.clip(idx[:, 0], 0, gx - 1)
    iy = np.clip(idx[:, 1], 0, gy - 1)
    iz = np.clip(idx[:, 2], 0, gz - 1)

    ray_traversed = np.zeros(grid, dtype=bool)
    ray_traversed[ix, iy, iz] = True

    # Ignore ground-level z <= 3 (-3.5m to -3.0m) where grazing rays skim driveable surface.
    ray_traversed[:, :, :4] = False
    occupied_non_ground = (occ_labels > 0) & (occ_labels != 255) & (occ_labels != 11) & (occ_labels != 13) & (occ_labels != 14)
    violations = ray_traversed & occupied_non_ground

    trav_count = int(ray_traversed.sum())
    viol_count = int(violations.sum())
    return dict(
        status='checked',
        ray_count=int(len(pts)),
        traversed_air_voxels=trav_count,
        violation_voxels=viol_count,
        violation_rate=float(viol_count / max(1, trav_count)),
        violation_bev_mask=violations.any(axis=2),
    )


def ground_and_floating_check(
    occ_labels: np.ndarray,
    bounds=occupancy.BOUNDS,
    voxel_size=occupancy.VOXEL_SIZE,
) -> dict:
    """Alg 3B: Detect dynamic foreground clusters floating > 2.0m above ground without support."""
    dyn_mask = np.isin(occ_labels, list(DYNAMIC_CLASS_IDS))
    # Estimate nominal ground z-index from driveable_surface/sidewalk/terrain (default z=6 ~ -2.0m).
    ground_mask = np.isin(occ_labels, [11, 13, 14])
    if ground_mask.any():
        _, _, gz = np.nonzero(ground_mask)
        ground_z = int(np.median(gz))
    else:
        ground_z = 6

    # A dynamic voxel at z >= ground_z + 5 (+2.5m above ground) with empty space below is floating.
    high_z_start = min(occ_labels.shape[2] - 1, ground_z + 5)
    floating = np.zeros_like(dyn_mask, dtype=bool)
    for z in range(high_z_start, occ_labels.shape[2]):
        below_empty = (occ_labels[:, :, max(0, z - 3):z] == 0).all(axis=2)
        floating[:, :, z] = dyn_mask[:, :, z] & below_empty

    dyn_total = int(dyn_mask.sum())
    flt_count = int(floating.sum())
    return dict(
        status='checked',
        estimated_ground_z_index=ground_z,
        dynamic_voxels=dyn_total,
        floating_violation_voxels=flt_count,
        floating_violation_rate=float(flt_count / max(1, dyn_total)),
    )


def cross_modal_consistency_check(
    occ_labels: np.ndarray,
    detection_boxes: list[dict],
    detection_class_names: list[str],
    score_threshold: float = 0.35,
    bounds=occupancy.BOUNDS,
    voxel_size=occupancy.VOXEL_SIZE,
    grid=occupancy.GRID,
) -> dict:
    """Alg 3C: Audit Occupancy <-> 3D Detection Box agreement (FN risk vs unknown obstacles)."""
    bmin = np.asarray(bounds[:3], dtype=np.float64)
    vsize = np.asarray(voxel_size, dtype=np.float64)
    gx, gy, gz = grid

    box_footprint_bev = np.zeros((gx, gy), dtype=bool)
    det_checked = 0
    det_without_occ = []

    for b in detection_boxes:
        score = float(b.get('score', 0.0))
        if score < score_threshold:
            continue
        cls_name = detection_class_names[int(b['label'])]
        occ_cls = CENTERPOINT_NAME_TO_OCC_CLASS.get(cls_name)
        if occ_cls not in DYNAMIC_CLASS_IDS:
            continue
        cx, cy, cz = [float(v) for v in b['center']]
        dx, dy, dz = [float(v) for v in b['dimensions']]
        rad = 0.5 * float(np.hypot(dx, dy)) + 0.3
        ix0 = max(0, int(np.floor((cx - rad - bmin[0]) / vsize[0])))
        ix1 = min(gx, int(np.ceil((cx + rad - bmin[0]) / vsize[0])) + 1)
        iy0 = max(0, int(np.floor((cy - rad - bmin[1]) / vsize[1])))
        iy1 = min(gy, int(np.ceil((cy + rad - bmin[1]) / vsize[1])) + 1)
        iz0 = max(0, int(np.floor((cz - 0.5 * dz - 0.3 - bmin[2]) / vsize[2])))
        iz1 = min(gz, int(np.ceil((cz + 0.5 * dz + 0.3 - bmin[2]) / vsize[2])) + 1)
        if ix0 >= ix1 or iy0 >= iy1 or iz0 >= iz1:
            continue

        det_checked += 1
        box_footprint_bev[ix0:ix1, iy0:iy1] = True
        sub = occ_labels[ix0:ix1, iy0:iy1, iz0:iz1]
        occ_hits = int(((sub > 0) & (sub != 255)).sum())
        if occ_hits == 0:
            det_without_occ.append(dict(
                class_name=cls_name, score=round(score, 4),
                center=[round(cx, 2), round(cy, 2), round(cz, 2)],
            ))

    # Dynamic occupancy cells with no matching 3D box (potential general/unboxed obstacle)
    dyn_bev = np.isin(occ_labels, list(DYNAMIC_CLASS_IDS)).any(axis=2)
    occ_without_det_bev = dyn_bev & (~box_footprint_bev)
    dyn_bev_cnt = int(dyn_bev.sum())
    unboxed_cnt = int(occ_without_det_bev.sum())

    return dict(
        status='checked',
        checked_dynamic_boxes=det_checked,
        det_without_occ_count=len(det_without_occ),
        det_without_occ_samples=det_without_occ[:10],
        occ_without_det_bev_cells=unboxed_cnt,
        occ_without_det_ratio=float(unboxed_cnt / max(1, dyn_bev_cnt)),
    )


def kinematic_feasibility_check(
    occ_labels: np.ndarray,
    flow_mps: np.ndarray,
    static_speed_tol_mps: float = 0.25,
) -> dict:
    """Alg 3D: Verify physical per-class speed bounds & zero flow on static background."""
    speeds = np.linalg.norm(flow_mps, axis=-1)
    stat_mask = np.isin(occ_labels, list(STATIC_BACKGROUND_CLASS_IDS))
    stat_viol = stat_mask & (speeds > float(static_speed_tol_mps))

    speed_viol = np.zeros_like(stat_mask, dtype=bool)
    for cls_id, limit in CLASS_MAX_SPEED_MPS.items():
        speed_viol |= (occ_labels == cls_id) & (speeds > float(limit) + 0.5)

    stat_cnt = int(stat_mask.sum())
    dyn_cnt = int(np.isin(occ_labels, list(DYNAMIC_CLASS_IDS)).sum())
    return dict(
        status='checked',
        static_flow_violation_voxels=int(stat_viol.sum()),
        static_flow_violation_rate=float(stat_viol.sum() / max(1, stat_cnt)),
        speed_limit_violation_voxels=int(speed_viol.sum()),
        speed_limit_violation_rate=float(speed_viol.sum() / max(1, dyn_cnt)),
        max_predicted_speed_mps=float(speeds.max()) if speeds.size else 0.0,
    )


def extrinsic_calibration_drift_check(
    lidar_points_xyz: np.ndarray,
    camera_images_gray: dict[str, np.ndarray],
    lidar2img_by_cam: dict[str, np.ndarray],
    yaw_probe_deg: tuple[float, ...] = (-2.0, -1.0, 0.0, 1.0, 2.0),
) -> dict:
    """Alg 3E: Detect camera-LiDAR extrinsic drift via depth-edge <-> image-gradient score."""
    pts = np.asarray(lidar_points_xyz, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] < 3 or len(pts) < 100 or not camera_images_gray:
        return dict(status='skipped', drift_detected=False, cameras={})

    pts = pts[:, :3]
    ranges = np.linalg.norm(pts, axis=1)
    # Depth-discontinuity proxy: points with large neighbor range jump in scan order.
    r_jump = np.abs(np.diff(ranges, prepend=ranges[0]))
    edge_pts = pts[(ranges >= 3.0) & (ranges <= 45.0) & (r_jump >= 0.8)]
    if len(edge_pts) < 50:
        edge_pts = pts[(ranges >= 3.0) & (ranges <= 45.0)][::5]
    if len(edge_pts) > 3500:
        edge_pts = edge_pts[::max(1, len(edge_pts) // 3500)]

    ones = np.ones((len(edge_pts), 1), dtype=np.float64)
    pts_h = np.hstack([edge_pts, ones])  # (N, 4)

    cam_reports = {}
    any_drift = False

    for cam_name, gray in camera_images_gray.items():
        proj = lidar2img_by_cam.get(cam_name)
        if proj is None or gray is None:
            continue
        img = np.asarray(gray, dtype=np.float32)
        h, w = img.shape[:2]
        # Fast NumPy Sobel-like gradient magnitude (no OpenCV dependency required).
        gx = np.abs(img[:, 2:] - img[:, :-2])
        gy = np.abs(img[2:, :] - img[:-2, :])
        grad = np.zeros_like(img)
        grad[1:-1, 1:-1] = np.hypot(gx[1:-1, :], gy[:, 1:-1])
        grad /= max(1.0, float(np.percentile(grad, 95)))
        grad = np.clip(grad, 0.0, 1.5)

        scores = {}
        for deg in yaw_probe_deg:
            rad = np.deg2rad(deg)
            c, s = np.cos(rad), np.sin(rad)
            rz = np.array([
                [c, -s, 0.0, 0.0],
                [s,  c, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ], dtype=np.float64)
            cam_pts = (pts_h @ rz.T) @ np.asarray(proj, dtype=np.float64).T
            z = cam_pts[:, 2]
            in_front = z > 1.0
            if not in_front.any():
                scores[deg] = 0.0
                continue
            u = (cam_pts[in_front, 0] / z[in_front]).astype(np.int64)
            v = (cam_pts[in_front, 1] / z[in_front]).astype(np.int64)
            in_img = (u >= 1) & (u < w - 1) & (v >= 1) & (v < h - 1)
            scores[deg] = float(grad[v[in_img], u[in_img]].mean()) if in_img.any() else 0.0

        score_0 = scores.get(0.0, 0.0)
        best_deg = max(scores, key=lambda d: scores[d])
        best_score = scores[best_deg]
        # Flag drift only if a shifted yaw beats 0 deg by a clear relative margin (>12%).
        drifted = (abs(best_deg) >= 1.0) and (best_score > score_0 * 1.12 + 0.02)
        if drifted:
            any_drift = True
        cam_reports[cam_name] = dict(
            alignment_score_0deg=round(score_0, 4),
            best_probe_yaw_deg=best_deg,
            best_probe_score=round(best_score, 4),
            drift_warning=drifted,
        )

    return dict(
        status='checked',
        drift_detected=any_drift,
        cameras=cam_reports,
    )


def run_all_physics_checks(
    occ_labels: np.ndarray,
    flow_mps: np.ndarray,
    lidar_points_xyz: np.ndarray | None = None,
    detection_boxes: list[dict] | None = None,
    detection_class_names: list[str] | None = None,
    camera_images_gray: dict[str, np.ndarray] | None = None,
    lidar2img_by_cam: dict[str, np.ndarray] | None = None,
) -> dict:
    """Run all 5 deterministic CPU physics/geometry guards without altering predictions."""
    c3a = ray_casting_free_space_check(occ_labels, lidar_points_xyz) if lidar_points_xyz is not None else dict(status='skipped', violation_voxels=0, violation_rate=0.0)
    c3b = ground_and_floating_check(occ_labels)
    c3c = (
        cross_modal_consistency_check(occ_labels, detection_boxes, detection_class_names)
        if (detection_boxes is not None and detection_class_names is not None)
        else dict(status='skipped', det_without_occ_count=0, occ_without_det_bev_cells=0)
    )
    c3d = kinematic_feasibility_check(occ_labels, flow_mps)
    c3e = (
        extrinsic_calibration_drift_check(lidar_points_xyz, camera_images_gray, lidar2img_by_cam)
        if (lidar_points_xyz is not None and camera_images_gray and lidar2img_by_cam)
        else dict(status='skipped', drift_detected=False, cameras={})
    )

    # Composite normalized violation score in [0, 1] for downstream Hard-Case Mining.
    violation_score = min(
        1.0,
        4.0 * float(c3a.get('violation_rate', 0.0))
        + 3.0 * float(c3b.get('floating_violation_rate', 0.0))
        + 0.15 * float(c3c.get('det_without_occ_count', 0))
        + 2.0 * float(c3d.get('static_flow_violation_rate', 0.0))
        + (0.35 if c3e.get('drift_detected', False) else 0.0),
    )

    # Strip non-JSON mask from report dict while returning it cleanly separately.
    ray_mask = c3a.pop('violation_bev_mask', None)
    return dict(
        alg_3a_ray_casting=c3a,
        alg_3b_ground_floating=c3b,
        alg_3c_cross_modal=c3c,
        alg_3d_kinematic=c3d,
        alg_3e_extrinsic_drift=c3e,
        composite_physics_violation_score=round(violation_score, 5),
        _ray_violation_bev_mask=ray_mask,
    )
