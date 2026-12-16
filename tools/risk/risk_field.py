"""Tầng 5: 4D Corridor TTC, Mobileye RSS, Occlusion-Shadow Emergence & What-If Probe.

STRICT SAFETY CONTRACT: Offline analysis & visualization ONLY; never outputs
actuator commands or controls any vehicle.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np

from tools import evaluate_occupancy as occupancy
from tools.forecasting.flow_gt import DYNAMIC_CLASS_IDS


def compute_rss_envelope(
    ego_speed_mps: float,
    reaction_time_s: float = 0.75,
    max_accel_mps2: float = 2.0,
    min_brake_mps2: float = 4.5,
    ego_width_m: float = 1.9,
    ego_length_m: float = 4.6,
) -> dict:
    """Alg 5B: Mobileye RSS-inspired longitudinal & lateral safety distances."""
    v = max(0.0, float(ego_speed_mps))
    tau = float(reaction_time_s)
    d_long = v * tau + 0.5 * max_accel_mps2 * (tau ** 2) + ((v + max_accel_mps2 * tau) ** 2) / (2.0 * min_brake_mps2)
    d_long = max(ego_length_m * 0.6 + 1.5, d_long)
    d_lat = 0.5 * ego_width_m + 0.65 + 0.04 * v
    return dict(
        ego_speed_mps=round(v, 3),
        rss_longitudinal_m=round(float(d_long), 3),
        rss_lateral_half_width_m=round(float(d_lat), 3),
    )


def compute_occlusion_shadow_map(
    occ_labels: np.ndarray,
    bounds=occupancy.BOUNDS,
    voxel_size=occupancy.VOXEL_SIZE,
    max_range_m: float = 32.0,
    v_emerge_mps: float = 3.5,
) -> dict:
    """Alg 5C: 360-ray 2D BEV visibility sweep detecting shadow-emergence zones behind tall obstacles."""
    gx, gy, _ = occ_labels.shape
    bmin = np.asarray(bounds[:2], dtype=np.float64)
    vsize = np.asarray(voxel_size[:2], dtype=np.float64)

    # Tall occluders: vehicles, buses, trucks, manmade structures at z >= 5 (above road).
    occluder_classes = [1, 3, 4, 5, 9, 10, 15]
    occluder_bev = np.isin(occ_labels[:, :, 5:13], occluder_classes).any(axis=2)
    road_bev = np.isin(occ_labels[:, :, :8], [11, 13]).any(axis=2)

    shadow_risk = np.zeros((gx, gy), dtype=np.float32)
    angles = np.linspace(0.0, 2.0 * np.pi, 360, endpoint=False)
    radii = np.arange(1.5, max_range_m, 0.5)

    occluded_cells = 0
    for theta in angles:
        ct, st = np.cos(theta), np.sin(theta)
        xs = np.floor((radii * ct - bmin[0]) / vsize[0]).astype(np.int64)
        ys = np.floor((radii * st - bmin[1]) / vsize[1]).astype(np.int64)
        valid = (xs >= 0) & (xs < gx) & (ys >= 0) & (ys < gy)
        xs, ys, rs = xs[valid], ys[valid], radii[valid]
        hits = np.flatnonzero(occluder_bev[xs, ys])
        if len(hits) == 0:
            continue
        first_hit = int(hits[0])
        # Mark shadow zone 1.0m to 7.0m directly behind the occluder edge!
        behind_start = first_hit + 2
        behind_end = min(len(xs), first_hit + 15)
        if behind_start < behind_end:
            bx, by, br = xs[behind_start:behind_end], ys[behind_start:behind_end], rs[behind_start:behind_end]
            # Higher emergence risk when shadow is close to ego and adjacent to road/sidewalk.
            prox = np.clip(1.0 - (br / max_range_m), 0.1, 1.0)
            road_mul = np.where(road_bev[bx, by], 1.0, 0.45)
            risk_vals = (0.75 * prox * road_mul).astype(np.float32)
            shadow_risk[bx, by] = np.maximum(shadow_risk[bx, by], risk_vals)
            occluded_cells += int((risk_vals > 0.25).sum())

    return dict(
        v_emerge_assumed_mps=v_emerge_mps,
        high_risk_shadow_cells=occluded_cells,
        max_shadow_risk=round(float(shadow_risk.max()), 4),
        _shadow_risk_bev=shadow_risk,
    )


def evaluate_counterfactual_trajectories(
    occ_horizons: np.ndarray,                 # (3, 200, 200, 16) uint8
    ego_velocity_xy: tuple[float, float],     # (vx, vy) in anchor LIDAR_TOP m/s
    conformal_occ_mask_bev: np.ndarray | None = None,
    shadow_risk_bev: np.ndarray | None = None,
    horizon_dts_s: tuple[float, ...] = (0.5, 1.0, 1.5),
    bounds=occupancy.BOUNDS,
    voxel_size=occupancy.VOXEL_SIZE,
) -> dict:
    """Alg 5A + 5D: Evaluate TTC, RSS, and Conformal risk along 3 What-If reference corridors."""
    vx0, vy0 = float(ego_velocity_xy[0]), float(ego_velocity_xy[1])
    speed = float(np.hypot(vx0, vy0))
    # Fallback heading along +X (forward in ego/LIDAR if nearly stationary)
    if speed >= 0.3:
        hx, hy = vx0 / speed, vy0 / speed
    else:
        hx, hy = 0.0, 1.0  # nuScenes LIDAR_TOP +Y is typically forward; overridden when moving
    lx, ly = -hy, hx  # left normal

    rss = compute_rss_envelope(speed)
    bmin = np.asarray(bounds[:2], dtype=np.float64)
    vsize = np.asarray(voxel_size[:2], dtype=np.float64)
    gx, gy = occ_horizons.shape[1], occ_horizons.shape[2]

    # Obstacle classes (exclude free=0, driveable_surface=11, other_flat=12, sidewalk=13, terrain=14)
    obstacle_classes = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 16]
    obs_bevs = [np.isin(occ_horizons[h, :, :, 4:14], obstacle_classes).any(axis=2) for h in range(3)]

    corridors = {
        'keep_velocity': lambda t: (vx0 * t, vy0 * t),
        'gentle_brake': lambda t: (
            hx * max(0.0, speed * t - 0.5 * 2.5 * t * t),
            hy * max(0.0, speed * t - 0.5 * 2.5 * t * t),
        ),
        'mild_lateral_offset': lambda t: (
            vx0 * t + lx * min(0.8, 0.6 * t),
            vy0 * t + ly * min(0.8, 0.6 * t),
        ),
    }

    results = {}
    ego_half_w = 1.05
    ego_half_l = 2.35

    for cname, traj_fn in corridors.items():
        min_ttc = None
        conformal_hits = 0
        shadow_exposure = 0.0
        step_reports = []
        path_points = []

        for h_idx, dt in enumerate(horizon_dts_s):
            px, py = traj_fn(dt)
            path_points.append([round(px, 2), round(py, 2)])
            rad = max(ego_half_w, ego_half_l)
            ix0 = max(0, int(np.floor((px - rad - bmin[0]) / vsize[0])))
            ix1 = min(gx, int(np.ceil((px + rad - bmin[0]) / vsize[0])) + 1)
            iy0 = max(0, int(np.floor((py - rad - bmin[1]) / vsize[1])))
            iy1 = min(gy, int(np.ceil((py + rad - bmin[1]) / vsize[1])) + 1)
            if ix0 >= ix1 or iy0 >= iy1:
                continue

            obs_patch = obs_bevs[h_idx][ix0:ix1, iy0:iy1]
            hit_cells = int(obs_patch.sum())
            if hit_cells > 0 and min_ttc is None:
                min_ttc = dt

            if conformal_occ_mask_bev is not None:
                conformal_hits += int(conformal_occ_mask_bev[ix0:ix1, iy0:iy1].sum())
            if shadow_risk_bev is not None:
                shadow_exposure = max(shadow_exposure, float(shadow_risk_bev[ix0:ix1, iy0:iy1].max()))

            step_reports.append(dict(horizon_s=dt, center_xy=[round(px, 2), round(py, 2)], obstacle_cells=hit_cells))

        risk_score = min(
            1.0,
            (0.95 if (min_ttc is not None and min_ttc <= 0.5) else
             0.70 if (min_ttc is not None and min_ttc <= 1.0) else
             0.45 if min_ttc is not None else 0.0)
            + 0.35 * shadow_exposure
            + min(0.25, 0.015 * conformal_hits),
        )
        level = 'HIGH_RISK' if risk_score >= 0.65 else ('CAUTION' if risk_score >= 0.28 else 'SAFE')
        results[cname] = dict(
            min_ttc_s=min_ttc,
            conformal_alert_cells=conformal_hits,
            max_occlusion_shadow_exposure=round(shadow_exposure, 4),
            risk_score=round(risk_score, 4),
            risk_level=level,
            waypoints_xy=path_points,
            steps=step_reports,
        )

    nominal = results['keep_velocity']
    return dict(
        analysis_only_no_vehicle_control=True,
        rss_envelope=rss,
        nominal_risk_score=nominal['risk_score'],
        nominal_risk_level=nominal['risk_level'],
        nominal_min_ttc_s=nominal['min_ttc_s'],
        corridors=results,
    )


def render_safety_risk_bev_png(
    path: Path,
    occ_anchor: np.ndarray,
    palette: list,
    shadow_risk_bev: np.ndarray,
    aleatoric_bev: np.ndarray,
    risk_report: dict,
    ray_violation_bev: np.ndarray | None = None,
    title: str = 'RAV25 Safety, Conformal Uncertainty & Occlusion Risk',
) -> None:
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.colors import ListedColormap

    occupied = (occ_anchor != 0) & (occ_anchor != 255)
    last = np.where(occupied, np.arange(occ_anchor.shape[2]), -1).max(axis=2)
    xy = np.take_along_axis(occ_anchor, np.maximum(last, 0)[..., None], axis=2)[..., 0]
    xy[last < 0] = 0

    colors = np.asarray(palette, dtype=np.float64)[:17] / 255.0
    cmap = ListedColormap(colors)

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2), constrained_layout=True)

    # Panel 1: Semantic BEV + 3 Counterfactual What-If Corridors + Ray Violations
    axes[0].imshow(xy.T, origin='lower', extent=(-50, 50, -50, 50), cmap=cmap, vmin=-0.5, vmax=16.5, interpolation='nearest')
    if ray_violation_bev is not None and ray_violation_bev.any():
        vx, vy = np.nonzero(ray_violation_bev)
        axes[0].scatter(-50 + (vx + 0.5) * 0.5, -50 + (vy + 0.5) * 0.5, s=4, c='#ff00ff', label='Ray Ghost Violation')
    styles = {'keep_velocity': ('#ff1744', '-'), 'gentle_brake': ('#00e676', '--'), 'mild_lateral_offset': ('#ffea00', ':')}
    for cname, (col, ls) in styles.items():
        pts = np.array([[0.0, 0.0], *risk_report['corridors'][cname]['waypoints_xy']])
        axes[0].plot(pts[:, 0], pts[:, 1], color=col, linestyle=ls, linewidth=2.2, label=cname)
    axes[0].legend(loc='upper right', fontsize=8)
    axes[0].set_title(f'4D BEV + What-If Corridors ({risk_report["nominal_risk_level"]})', fontsize=10)

    # Panel 2: Occlusion-Shadow Emergence Risk
    im1 = axes[1].imshow(shadow_risk_bev.T, origin='lower', extent=(-50, 50, -50, 50), cmap='YlOrRd', vmin=0, vmax=0.8)
    axes[1].set_title('Occlusion-Shadow Emergence Risk (Alg 5C)', fontsize=10)
    fig.colorbar(im1, ax=axes[1], fraction=0.046)

    # Panel 3: Calibrated Aleatoric Uncertainty
    im2 = axes[2].imshow(aleatoric_bev.T, origin='lower', extent=(-50, 50, -50, 50), cmap='viridis', vmin=0, vmax=0.6)
    axes[2].set_title('Calibrated Aleatoric Entropy (Alg 4C)', fontsize=10)
    fig.colorbar(im2, ax=axes[2], fraction=0.046)

    for ax in axes:
        ax.set_xlabel('anchor LiDAR x (m)')
        ax.set_ylabel('anchor LiDAR y (m)')
        ax.set_xlim(-35, 35)
        ax.set_ylim(-35, 35)

    fig.suptitle(title, fontsize=11)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=115)
    plt.close(fig)
