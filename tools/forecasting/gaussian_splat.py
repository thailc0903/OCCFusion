"""Continuous CTRV 3D Dynamic Gaussians & Probabilistic Gaussian-to-Voxel Splatting.

Inspired by GaussianWorld / GaussianFormer-2 (CVPR 2025): represents confirmed
moving dynamic clusters as continuous 3D Gaussians (mu, Sigma, class, velocity)
in anchor LIDAR_TOP R^3, propagates them smoothly over future horizons without
discrete 0.5m voxel-staircase jitter, and splats them onto the 200x200x16 grid.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from tools import evaluate_occupancy as occupancy
from tools.forecasting.flow_gt import DYNAMIC_CLASS_IDS


@dataclass(frozen=True)
class DynamicGaussian3D:
    """One continuous 3D semantic Gaussian primitive in anchor LIDAR_TOP metres."""
    class_id: int
    mean_xyz: np.ndarray        # (3,) float64 metres
    std_xyz: np.ndarray         # (3,) float64 metres (axis-aligned stds >= 0.45m)
    velocity_xy: np.ndarray     # (2,) float64 m/s
    confidence: float           # [0, 1]
    voxel_count: int


def extract_moving_gaussians(
    anchor_labels: np.ndarray,
    anchor_prob: np.ndarray,
    eff_flow_bev: np.ndarray,
    min_speed_mps: float = 1.25,
    bounds=occupancy.BOUNDS,
    voxel_size=occupancy.VOXEL_SIZE,
) -> list[DynamicGaussian3D]:
    """Fit continuous 3D Gaussian primitives to confirmed moving dynamic clusters."""
    from tools.forecasting.kinematic_priors import _connected_components_2d

    bmin = np.asarray(bounds[:3], dtype=np.float64)
    vsize = np.asarray(voxel_size, dtype=np.float64)
    speed_bev = np.hypot(eff_flow_bev[0], eff_flow_bev[1])
    moving_bev = speed_bev >= float(min_speed_mps)
    if not moving_bev.any():
        return []

    gaussians: list[DynamicGaussian3D] = []
    for cls_id in DYNAMIC_CLASS_IDS:
        cls_3d = anchor_labels == cls_id
        cls_bev = cls_3d.any(axis=2) & moving_bev
        if not cls_bev.any():
            continue
        min_cells = 1 if cls_id in (2, 6, 7) else 2
        comps = _connected_components_2d(cls_bev, min_cells=min_cells)
        for pts_xy, _ in comps:
            xs_2d, ys_2d = pts_xy[:, 0], pts_xy[:, 1]
            # Gather all 3D occupied voxels belonging to this 2D cluster
            sub_mask = cls_3d[xs_2d, ys_2d, :]  # (K, Z)
            k_idx, z_idx = np.nonzero(sub_mask)
            if len(k_idx) == 0:
                continue
            vx_i = xs_2d[k_idx]
            vy_i = ys_2d[k_idx]
            vz_i = z_idx

            pts_3d = np.column_stack([
                bmin[0] + (vx_i + 0.5) * vsize[0],
                bmin[1] + (vy_i + 0.5) * vsize[1],
                bmin[2] + (vz_i + 0.5) * vsize[2],
            ])
            weights = np.clip(anchor_prob[vx_i, vy_i, vz_i].astype(np.float64), 0.1, 1.0)
            w_sum = float(weights.sum())
            mean_xyz = (pts_3d * weights[:, None]).sum(axis=0) / w_sum
            var_xyz = ((pts_3d - mean_xyz) ** 2 * weights[:, None]).sum(axis=0) / w_sum
            # Floor std at 0.45m (sub-voxel smoothness) and cap at realistic object bounds.
            std_xyz = np.clip(np.sqrt(var_xyz + 0.12), 0.45, 4.5)

            vel_x = float(np.median(eff_flow_bev[0, xs_2d, ys_2d]))
            vel_y = float(np.median(eff_flow_bev[1, xs_2d, ys_2d]))
            if np.hypot(vel_x, vel_y) < min_speed_mps:
                continue
            gaussians.append(DynamicGaussian3D(
                class_id=int(cls_id),
                mean_xyz=mean_xyz,
                std_xyz=std_xyz,
                velocity_xy=np.array([vel_x, vel_y], dtype=np.float64),
                confidence=float(weights.mean()),
                voxel_count=len(k_idx),
            ))
    return gaussians


def splat_gaussians_to_horizon(
    gaussians: list[DynamicGaussian3D],
    dt_s: float,
    logits_h: np.ndarray,
    flow_3d_h: np.ndarray,
    process_noise_mps: float = 0.22,
    bounds=occupancy.BOUNDS,
    voxel_size=occupancy.VOXEL_SIZE,
    grid=occupancy.GRID,
) -> None:
    """Propagate 3D Gaussians continuously by dt_s and splat into logits_h & flow_3d_h."""
    if not gaussians:
        return
    bmin = np.asarray(bounds[:3], dtype=np.float64)
    vsize = np.asarray(voxel_size, dtype=np.float64)
    gx, gy, gz = grid

    for g in gaussians:
        pred_mean = g.mean_xyz.copy()
        pred_mean[0] += g.velocity_xy[0] * dt_s
        pred_mean[1] += g.velocity_xy[1] * dt_s
        # Continuous covariance growth with forecast horizon (uncertainty diffusion).
        pred_std = np.sqrt(g.std_xyz ** 2 + (process_noise_mps * dt_s) ** 2)

        lo = np.maximum(0, np.floor((pred_mean - 2.2 * pred_std - bmin) / vsize).astype(int))
        hi = np.minimum(
            np.array([gx, gy, gz], dtype=int),
            np.ceil((pred_mean + 2.2 * pred_std - bmin) / vsize).astype(int) + 1,
        )
        if np.any(lo >= hi):
            continue

        cx = bmin[0] + (np.arange(lo[0], hi[0]) + 0.5) * vsize[0]
        cy = bmin[1] + (np.arange(lo[1], hi[1]) + 0.5) * vsize[1]
        cz = bmin[2] + (np.arange(lo[2], hi[2]) + 0.5) * vsize[2]

        dx2 = ((cx - pred_mean[0]) / pred_std[0]) ** 2
        dy2 = ((cy - pred_mean[1]) / pred_std[1]) ** 2
        dz2 = ((cz - pred_mean[2]) / pred_std[2]) ** 2
        mahal2 = dx2[:, None, None] + dy2[None, :, None] + dz2[None, None, :]
        alpha = np.exp(-0.5 * mahal2).astype(np.float32)  # peak 1.0 at continuous center

        active = alpha >= 0.25
        if not active.any():
            continue

        sl = (slice(lo[0], hi[0]), slice(lo[1], hi[1]), slice(lo[2], hi[2]))
        sub_logits = logits_h[sl]
        boost = (2.6 * g.confidence * alpha[active]).astype(np.float32)
        target_score = sub_logits[..., 0][active] + boost
        cur_cls = sub_logits[..., g.class_id][active]
        sub_logits[..., g.class_id][active] = np.maximum(cur_cls, target_score)
        logits_h[sl] = sub_logits

        sub_flow = flow_3d_h[sl]
        sub_flow[..., 0][active] = float(g.velocity_xy[0])
        sub_flow[..., 1][active] = float(g.velocity_xy[1])
        flow_3d_h[sl] = sub_flow
