"""Phase 3: Synchronized Multi-Sensor Adverse Weather & Drift Engine (Robo3D + RoboBEV)
+ Spatial Sensor-Health Log-Odds Adaptive Ensemble.

CRITICAL PROVENANCE RULE:
  - Operates strictly in-RAM on copies of (imgs, lidar_points, radar_points, lidar2img).
  - Never mutates raw nuScenes files on disk.
  - Every corrupted output is explicitly tagged with input_mode='simulated_corruption',
    scenario name, severity, and deterministic RNG seed.
"""
from __future__ import annotations

import numpy as np


SUPPORTED_SCENARIOS = (
    'clean',
    'rain_s1',
    'rain_s2',
    'rain_s3',
    'fog_s2',
    'low_light_s2',
    'cam_front_drop',
    'lidar_drop_50pct',
    'extrinsic_drift_2deg',
)


def _corrupt_camera_rain(img_bgr: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
    """Apply physical rain streaks, slight contrast loss, and lens blur proxy (NumPy-only)."""
    out = img_bgr.astype(np.float32)
    h, w = out.shape[:2]
    # Mild darkening + atmospheric veil
    veil = {1: 12.0, 2: 24.0, 3: 38.0}[severity]
    contrast = {1: 0.92, 2: 0.84, 3: 0.74}[severity]
    out = out * contrast + veil

    # Diagonal rain streaks
    num_streaks = {1: 450, 2: 1100, 3: 2200}[severity]
    streak_len = {1: 14, 2: 22, 3: 32}[severity]
    brightness = {1: 40.0, 2: 65.0, 3: 90.0}[severity]
    ys = rng.integers(0, max(1, h - streak_len), size=num_streaks)
    xs = rng.integers(0, max(1, w - 8), size=num_streaks)
    for k in range(streak_len):
        dx = k // 4
        out[ys + k, np.minimum(w - 1, xs + dx), :] += brightness

    # Fast 3x3 box blur for severity >= 2 (simulates wet windshield / droplet bokeh)
    if severity >= 2 and h > 4 and w > 4:
        blur = (
            out[:-2, :-2] + out[:-2, 1:-1] + out[:-2, 2:]
            + out[1:-1, :-2] + out[1:-1, 1:-1] + out[1:-1, 2:]
            + out[2:, :-2] + out[2:, 1:-1] + out[2:, 2:]
        ) / 9.0
        alpha = 0.35 if severity == 2 else 0.55
        out[1:-1, 1:-1] = (1.0 - alpha) * out[1:-1, 1:-1] + alpha * blur

    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def _corrupt_camera_fog(img_bgr: np.ndarray, severity: int) -> np.ndarray:
    """Koschmieder atmospheric scattering veil proxy (stronger near horizon/upper image)."""
    out = img_bgr.astype(np.float32)
    h, _ = out.shape[:2]
    # Vertical depth proxy: upper rows are farther -> stronger fog transmission loss
    y_norm = np.linspace(0.85, 0.25, h, dtype=np.float32)[:, None, None]
    beta = {1: 0.35, 2: 0.58, 3: 0.78}[severity]
    t = np.exp(-beta * y_norm * 2.0)
    airlight = 215.0
    out = out * t + airlight * (1.0 - t)
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def _corrupt_camera_low_light(img_bgr: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
    """Gamma darkening + shot/read sensor noise."""
    norm = np.clip(img_bgr.astype(np.float32) / 255.0, 0.0, 1.0)
    gamma = {1: 1.8, 2: 2.6, 3: 3.4}[severity]
    noise_std = {1: 6.0, 2: 12.0, 3: 20.0}[severity]
    dark = (norm ** gamma) * 255.0
    noise = rng.normal(0.0, noise_std, size=dark.shape).astype(np.float32)
    return np.clip(dark + noise, 0.0, 255.0).astype(np.uint8)


def _corrupt_lidar_rain_or_fog(
    pts: np.ndarray,
    severity: int,
    rng: np.random.Generator,
    mode: str = 'rain',
) -> np.ndarray:
    """Beer-Lambert range-dependent dropout + near-field backscatter clutter."""
    if len(pts) == 0:
        return pts.copy()
    arr = pts.astype(np.float32, copy=True)
    r = np.linalg.norm(arr[:, :3], axis=1)

    if mode == 'rain':
        alpha = {1: 0.012, 2: 0.025, 3: 0.042}[severity]
        jitter_std = {1: 0.03, 2: 0.06, 3: 0.11}[severity]
        scatter_ratio = {1: 0.015, 2: 0.035, 3: 0.065}[severity]
    else:  # fog
        alpha = {1: 0.018, 2: 0.035, 3: 0.055}[severity]
        jitter_std = {1: 0.04, 2: 0.08, 3: 0.13}[severity]
        scatter_ratio = {1: 0.025, 2: 0.055, 3: 0.09}[severity]

    keep_prob = np.exp(-alpha * np.maximum(0.0, r - 4.0))
    keep = rng.random(len(arr)) < keep_prob
    # Always preserve at least 64 points so voxelizer never receives empty tensor
    if keep.sum() < 64:
        keep[:min(64, len(arr))] = True
    kept = arr[keep]
    kept[:, :3] += rng.normal(0.0, jitter_std, size=(len(kept), 3)).astype(np.float32)

    # Add near-field rain/fog backscatter clutter (2m..12m)
    n_scatter = max(1, int(len(kept) * scatter_ratio))
    sc = kept[rng.integers(0, len(kept), size=n_scatter)].copy()
    ang = rng.uniform(0.0, 2.0 * np.pi, size=n_scatter)
    rad = rng.uniform(2.0, 11.0, size=n_scatter)
    sc[:, 0] = rad * np.cos(ang)
    sc[:, 1] = rad * np.sin(ang)
    sc[:, 2] = rng.uniform(-1.5, 1.8, size=n_scatter)
    if sc.shape[1] >= 4:
        sc[:, 3] *= 0.25  # weak backscatter intensity
    return np.vstack([kept, sc]).astype(np.float32)


def apply_synchronized_corruption(
    imgs_bgr: list[np.ndarray],
    lidar_points: np.ndarray,
    radar_points: np.ndarray,
    lidar2img: list[np.ndarray],
    scenario: str,
    seed: int = 42,
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray, list[np.ndarray], dict]:
    """Apply synchronized multi-sensor corruption in-RAM without touching disk."""
    if scenario not in SUPPORTED_SCENARIOS:
        raise ValueError(f'Unsupported scenario {scenario!r}. Choose from {SUPPORTED_SCENARIOS}')

    rng = np.random.default_rng(int(seed))
    out_imgs = [im.copy() for im in imgs_bgr]
    out_lidar = np.asarray(lidar_points, dtype=np.float32).copy()
    out_radar = np.asarray(radar_points, dtype=np.float32).copy()
    out_l2i = [np.asarray(m, dtype=np.float64).copy() for m in lidar2img]

    prov = dict(
        input_mode='clean_real' if scenario == 'clean' else 'simulated_corruption',
        scenario=scenario,
        seed=int(seed),
        notes='',
    )

    if scenario == 'clean':
        return out_imgs, out_lidar, out_radar, out_l2i, prov

    if scenario.startswith('rain_s'):
        sev = int(scenario[-1])
        out_imgs = [_corrupt_camera_rain(im, sev, rng) for im in out_imgs]
        out_lidar = _corrupt_lidar_rain_or_fog(out_lidar, sev, rng, mode='rain')
        # Radar (77 GHz) is largely weather-resilient: only very mild jitter
        if len(out_radar) > 0:
            out_radar[:, :2] += rng.normal(0.0, 0.02 * sev, size=(len(out_radar), 2)).astype(np.float32)
        prov['notes'] = f'Synchronized Camera rain streaks + LiDAR Beer-Lambert attenuation (sev={sev}); Radar resilient'

    elif scenario == 'fog_s2':
        out_imgs = [_corrupt_camera_fog(im, 2) for im in out_imgs]
        out_lidar = _corrupt_lidar_rain_or_fog(out_lidar, 2, rng, mode='fog')
        prov['notes'] = 'Koschmieder camera haze + LiDAR fog attenuation (sev=2); Radar resilient'

    elif scenario == 'low_light_s2':
        out_imgs = [_corrupt_camera_low_light(im, 2, rng) for im in out_imgs]
        prov['notes'] = 'Camera low-light gamma darkening + shot noise (sev=2); LiDAR & Radar unaffected'

    elif scenario == 'cam_front_drop':
        if len(out_imgs) > 0:
            out_imgs[0] = np.zeros_like(out_imgs[0])
        prov['notes'] = 'CAM_FRONT complete blackout (sensor failure simulation)'

    elif scenario == 'lidar_drop_50pct':
        if len(out_lidar) > 128:
            keep = rng.random(len(out_lidar)) < 0.50
            if keep.sum() < 64:
                keep[:64] = True
            out_lidar = out_lidar[keep]
        prov['notes'] = 'Random 50% LiDAR beam/point dropout'

    elif scenario == 'extrinsic_drift_2deg':
        rad = np.deg2rad(2.0)
        c, s = float(np.cos(rad)), float(np.sin(rad))
        rz = np.array([
            [c, -s, 0.0, 0.0],
            [s,  c, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ], dtype=np.float64)
        out_l2i = [m @ rz for m in out_l2i]
        prov['notes'] = '+2.0 deg yaw extrinsic calibration drift on all lidar2img matrices'

    return out_imgs, out_lidar, out_radar, out_l2i, prov


def spatial_sensor_health_ensemble(
    preds_by_config: dict[str, tuple[np.ndarray, np.ndarray]],
    health_weights: dict[str, float] | None = None,
    num_classes: int = 17,
) -> tuple[np.ndarray, np.ndarray]:
    """Alg 1D: Spatial Sensor-Health Log-Odds Adaptive Ensemble across C+R, C+L, C+L+R.

    Combines top-1 predictions weighted by per-config sensor health * voxel confidence,
    avoiding global-pooling collapse when one modality degrades in adverse weather.
    """
    if not preds_by_config:
        raise ValueError('preds_by_config must be non-empty')

    default_w = {'CLR': 1.0, 'CL': 0.85, 'CR': 0.80}
    weights = health_weights or default_w

    first_lbl = next(iter(preds_by_config.values()))[0]
    score_acc = np.zeros((*first_lbl.shape, num_classes), dtype=np.float32)
    w_total = 0.0

    for cfg_name, (lbl, prob) in preds_by_config.items():
        w = np.asarray(weights.get(cfg_name, 0.75),dtype=np.float32)
        if w.ndim==2 and w.shape==lbl.shape[:2]:
            w = w[...,None]
        if w.shape not in ((),lbl.shape,lbl.shape[:2]+(1,)) or not np.isfinite(w).all() or (w<0).any():
            raise ValueError('Invalid spatial sensor weights')
        if not np.any(w):
            continue
        p = np.clip(prob.astype(np.float32), 1.0 / num_classes + 1e-4, 0.999)
        rem = (1.0 - p) / (num_classes - 1)
        # Voxel-wise log-odds contribution
        log_rem = np.log(rem)
        log_top = np.log(p)
        score_acc += (w * log_rem)[..., None]
        # Add (log_top - log_rem) only at predicted top-1 class index
        delta = w * (log_top - log_rem)
        np.add.at(
            score_acc,
            (
                np.arange(lbl.shape[0])[:, None, None],
                np.arange(lbl.shape[1])[None, :, None],
                np.arange(lbl.shape[2])[None, None, :],
                lbl.astype(np.int64),
            ),
            delta,
        )
        w_total = w_total + w

    score_acc /= np.maximum(1e-6,w_total)[...,None]
    # Softmax over last axis
    max_s = score_acc.max(axis=-1, keepdims=True)
    exp_s = np.exp(np.clip(score_acc - max_s, -20.0, 0.0))
    probs = exp_s / np.clip(exp_s.sum(axis=-1, keepdims=True), 1e-6, None)
    ens_lbl = probs.argmax(axis=-1).astype(np.uint8)
    ens_prob = probs.max(axis=-1).astype(np.float32)
    return ens_lbl, ens_prob
