"""Tầng 4: Temperature Scaling + Hierarchical Split Conformal Prediction (α-OCC) + JSD.

Lightweight post-hoc CPU uncertainty stack (~0.5-1.5 ms overhead):
  4A: Temperature Scaling (fits T > 0 minimizing NLL, reports ECE / Brier / Reliability)
  4B: Hierarchical Split Conformal Prediction (α-OCC 2025): finite-sample coverage
      guarantee P(Y in C_{1-alpha}) >= 1 - alpha with separate rare-dynamic vs static
      group quantiles so pedestrians/bicycles are not drowned by free-space voxels.
  4C: Aleatoric Entropy/Margin + Epistemic Temporal-Warp / Cross-Modal Disagreement.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from tools.forecasting.flow_gt import DYNAMIC_CLASS_IDS, STATIC_BACKGROUND_CLASS_IDS


def reconstruct_soft_probs(
    top1_labels: np.ndarray,
    top1_probs: np.ndarray,
    num_classes: int = 17,
    temperature: float = 1.0,
) -> np.ndarray:
    """Reconstruct calibrated 17-class probabilities from saved (label, max_prob) + T."""
    p_max = np.clip(np.asarray(top1_probs, dtype=np.float32), 1.0 / num_classes + 1e-4, 0.9999)
    rem = (1.0 - p_max) / (num_classes - 1)
    # Log-odds relative to background uniform remainder: z_top - z_other = log(p_max / rem)
    delta_z = np.log(p_max / np.clip(rem, 1e-7, 1.0)) / max(0.05, float(temperature))
    exp_d = np.exp(np.clip(delta_z, -20.0, 20.0))
    cal_p_max = exp_d / (exp_d + (num_classes - 1))
    cal_rem = (1.0 - cal_p_max) / (num_classes - 1)

    probs = np.empty((*top1_labels.shape, num_classes), dtype=np.float32)
    probs[:] = cal_rem[..., None]
    np.put_along_axis(
        probs,
        np.clip(top1_labels, 0, num_classes - 1)[..., None].astype(np.int64),
        cal_p_max[..., None],
        axis=-1,
    )
    return probs


def compute_calibration_metrics(
    confidences: np.ndarray,
    correct_mask: np.ndarray,
    num_bins: int = 15,
) -> dict:
    """Compute ECE, Brier score (top-1), NLL proxy, and reliability diagram bins."""
    conf = np.clip(np.asarray(confidences, dtype=np.float64).reshape(-1), 1e-6, 1.0 - 1e-6)
    corr = np.asarray(correct_mask, dtype=np.float64).reshape(-1)
    n = len(conf)
    if n == 0:
        return dict(sample_count=0, ece=None, brier_top1=None, nll_top1=None, bins=[])

    edges = np.linspace(0.0, 1.0, num_bins + 1)
    ece = 0.0
    bins = []
    for i in range(num_bins):
        lo, hi = edges[i], edges[i + 1]
        in_bin = (conf >= lo) & (conf <= hi if i == num_bins - 1 else conf < hi)
        cnt = int(in_bin.sum())
        if cnt == 0:
            bins.append(dict(bin_low=round(float(lo), 4), bin_high=round(float(hi), 4),
                             count=0, avg_confidence=None, empirical_accuracy=None))
            continue
        avg_c = float(conf[in_bin].mean())
        acc = float(corr[in_bin].mean())
        ece += (cnt / n) * abs(acc - avg_c)
        bins.append(dict(
            bin_low=round(float(lo), 4), bin_high=round(float(hi), 4),
            count=cnt, avg_confidence=round(avg_c, 5), empirical_accuracy=round(acc, 5),
        ))

    brier = float(np.mean((conf - corr) ** 2))
    nll = float(-np.mean(corr * np.log(conf) + (1.0 - corr) * np.log(1.0 - conf)))
    return dict(
        sample_count=n,
        ece=round(ece, 6),
        brier_top1=round(brier, 6),
        nll_top1=round(nll, 6),
        mean_confidence=round(float(conf.mean()), 6),
        mean_accuracy=round(float(corr.mean()), 6),
        bins=bins,
    )


def fit_temperature_scaling(
    top1_probs: np.ndarray,
    correct_mask: np.ndarray,
    num_classes: int = 17,
    grid_t: np.ndarray | None = None,
) -> dict:
    """Alg 4A: Fit scalar temperature T > 0 minimizing binary top-1 NLL on calibration set."""
    p_max = np.clip(np.asarray(top1_probs, dtype=np.float64).reshape(-1), 1.0 / num_classes + 1e-4, 0.9999)
    corr = np.asarray(correct_mask, dtype=np.float64).reshape(-1)
    rem = (1.0 - p_max) / (num_classes - 1)
    raw_delta_z = np.log(p_max / np.clip(rem, 1e-7, 1.0))

    if grid_t is None:
        grid_t = np.concatenate([
            np.linspace(0.3, 2.0, 35),
            np.linspace(2.1, 6.0, 40),
        ])

    best_t = 1.0
    best_nll = 1e9
    for t_val in grid_t:
        exp_d = np.exp(np.clip(raw_delta_z / float(t_val), -20.0, 20.0))
        cal_p = np.clip(exp_d / (exp_d + (num_classes - 1)), 1e-6, 1.0 - 1e-6)
        nll = float(-np.mean(corr * np.log(cal_p) + (1.0 - corr) * np.log(1.0 - cal_p)))
        if nll < best_nll:
            best_nll = nll
            best_t = float(t_val)

    before = compute_calibration_metrics(p_max, corr)
    exp_best = np.exp(np.clip(raw_delta_z / best_t, -20.0, 20.0))
    cal_best = exp_best / (exp_best + (num_classes - 1))
    after = compute_calibration_metrics(cal_best, corr)
    return dict(
        fitted_temperature=round(best_t, 4),
        before=before,
        after=after,
        ece_reduction=round(float((before['ece'] or 0.0) - (after['ece'] or 0.0)), 6),
    )


@dataclass
class HierarchicalConformalCalibrator:
    """Alg 4B (α-OCC 2025): Group-conditional Split Conformal Prediction for 3D Occupancy.

    Computes finite-sample quantiles separately for:
      - group 'free'    : class 0
      - group 'dynamic' : classes 2,3,4,5,6,7,9,10 (rare/safety-critical VRUs & vehicles)
      - group 'static'  : classes 1,8,11..16
    Guarantees empirical coverage >= 1 - alpha per group on exchangeable calibration data.
    """
    alpha: float = 0.10
    temperature: float = 1.0
    q_free: float = 0.90
    q_dynamic: float = 0.95
    q_static: float = 0.92
    q_occupied_geo: float = 0.92

    @staticmethod
    def _finite_quantile(scores: np.ndarray, alpha: float) -> float:
        n = len(scores)
        if n == 0:
            return 1.0 - float(alpha)
        level = min(1.0, float(np.ceil((n + 1) * (1.0 - alpha))) / n)
        return float(np.quantile(scores, level, method='higher'))

    def fit(self, pred_labels: np.ndarray, pred_probs: np.ndarray, gt_labels: np.ndarray) -> dict:
        valid = gt_labels != 255
        p_lbl = pred_labels[valid]
        p_prb = pred_probs[valid]
        g_lbl = gt_labels[valid]

        # Compute calibrated top-1 prob and uniform remainder per voxel without materializing full 17ch.
        num_cls = 17
        p_max = np.clip(p_prb.astype(np.float64), 1.0 / num_cls + 1e-4, 0.9999)
        rem = (1.0 - p_max) / (num_cls - 1)
        exp_d = np.exp(np.clip(np.log(p_max / np.clip(rem, 1e-7, 1.0)) / max(0.05, self.temperature), -20.0, 20.0))
        cal_top1 = exp_d / (exp_d + (num_cls - 1))
        cal_other = (1.0 - cal_top1) / (num_cls - 1)

        true_prob = np.where(p_lbl == g_lbl, cal_top1, cal_other)
        non_conf = 1.0 - true_prob

        # Geometric occupied probability P(occupied | x) = 1 - P(free | x)
        p_free = np.where(p_lbl == 0, cal_top1, cal_other)
        p_occ = 1.0 - p_free
        gt_occ = g_lbl > 0

        free_scores = non_conf[g_lbl == 0]
        dyn_scores = non_conf[np.isin(g_lbl, list(DYNAMIC_CLASS_IDS))]
        stat_scores = non_conf[np.isin(g_lbl, [1, 8, *STATIC_BACKGROUND_CLASS_IDS])]
        occ_geo_scores = (1.0 - p_occ)[gt_occ]

        self.q_free = self._finite_quantile(free_scores, self.alpha)
        self.q_dynamic = self._finite_quantile(dyn_scores, self.alpha)
        self.q_static = self._finite_quantile(stat_scores, self.alpha)
        self.q_occupied_geo = self._finite_quantile(occ_geo_scores, self.alpha)

        return dict(
            alpha=self.alpha,
            target_coverage=round(1.0 - self.alpha, 4),
            quantiles=dict(
                q_free=round(self.q_free, 5),
                q_dynamic=round(self.q_dynamic, 5),
                q_static=round(self.q_static, 5),
                q_occupied_geo=round(self.q_occupied_geo, 5),
            ),
            calibration_counts=dict(
                free=int(len(free_scores)),
                dynamic=int(len(dyn_scores)),
                static=int(len(stat_scores)),
            ),
        )

    def predict_sets_and_verify(
        self,
        pred_labels: np.ndarray,
        pred_probs: np.ndarray,
        gt_labels: np.ndarray | None = None,
    ) -> dict:
        """Compute per-voxel conformal prediction set size, safety mask & empirical coverage."""
        num_cls = 17
        p_max = np.clip(pred_probs.astype(np.float32), 1.0 / num_cls + 1e-4, 0.9999)
        rem = (1.0 - p_max) / (num_cls - 1)
        exp_d = np.exp(np.clip(np.log(p_max / np.clip(rem, 1e-7, 1.0)) / max(0.05, self.temperature), -20.0, 20.0))
        cal_top1 = (exp_d / (exp_d + (num_cls - 1))).astype(np.float32)
        cal_other = ((1.0 - cal_top1) / (num_cls - 1)).astype(np.float32)

        # Check inclusion thresholds for each group: 1 - p_c <= q_group <=> p_c >= 1 - q_group.
        thr_free = 1.0 - self.q_free
        thr_dyn = 1.0 - self.q_dynamic
        thr_stat = 1.0 - self.q_static

        p_free = np.where(pred_labels == 0, cal_top1, cal_other)
        p_occ = 1.0 - p_free
        conformal_occupied_alert = (1.0 - p_occ) <= self.q_occupied_geo

        # Dynamic-class conformal inclusion: either top1 is dynamic and passes thr_dyn,
        # OR even non-top1 dynamic class passes thr_dyn (high uncertainty!).
        is_top1_dyn = np.isin(pred_labels, list(DYNAMIC_CLASS_IDS))
        conformal_dynamic_alert = (
            (is_top1_dyn & (cal_top1 >= thr_dyn))
            | ((~is_top1_dyn) & (cal_other >= thr_dyn))
        )

        # Approximate conformal set size per voxel (1..17)
        in_free = (p_free >= thr_free).astype(np.uint8)
        in_dyn_other = (cal_other >= thr_dyn).astype(np.uint8) * len(DYNAMIC_CLASS_IDS)
        in_stat_other = (cal_other >= thr_stat).astype(np.uint8) * (num_cls - 1 - len(DYNAMIC_CLASS_IDS))
        set_size = np.clip(in_free + in_dyn_other + in_stat_other + (cal_top1 >= thr_stat).astype(np.uint8), 1, num_cls)

        report = dict(
            mean_conformal_set_size=round(float(set_size.mean()), 4),
            conformal_occupied_alert_voxels=int(conformal_occupied_alert.sum()),
            conformal_dynamic_alert_voxels=int(conformal_dynamic_alert.sum()),
            _conformal_occupied_mask=conformal_occupied_alert,
            _conformal_dynamic_mask=conformal_dynamic_alert,
            _set_size_grid=set_size,
        )

        if gt_labels is not None:
            valid = gt_labels != 255
            g = gt_labels[valid]
            p_true = np.where(pred_labels[valid] == g, cal_top1[valid], cal_other[valid])
            s_true = 1.0 - p_true
            q_per_gt = np.where(
                g == 0, self.q_free,
                np.where(np.isin(g, list(DYNAMIC_CLASS_IDS)), self.q_dynamic, self.q_static),
            )
            covered = s_true <= q_per_gt
            dyn_g = np.isin(g, list(DYNAMIC_CLASS_IDS))
            report['empirical_coverage_overall'] = round(float(covered.mean()), 5) if len(covered) else None
            report['empirical_coverage_dynamic'] = round(float(covered[dyn_g].mean()), 5) if dyn_g.any() else None
            report['empirical_coverage_geo_occupied'] = (
                round(float(conformal_occupied_alert[valid & (gt_labels > 0)].mean()), 5)
                if (valid & (gt_labels > 0)).any() else None
            )
        return report


def compute_uncertainty_maps(
    anchor_labels: np.ndarray,
    anchor_prob: np.ndarray,
    warped_prev_labels: np.ndarray | None = None,
    warped_prev_valid: np.ndarray | None = None,
    temperature: float = 1.0,
) -> dict:
    """Alg 4C: Aleatoric normalized entropy + Epistemic temporal-warp disagreement."""
    num_cls = 17
    p_max = np.clip(anchor_prob.astype(np.float32), 1.0 / num_cls + 1e-4, 0.9999)
    rem = (1.0 - p_max) / (num_cls - 1)
    exp_d = np.exp(np.clip(np.log(p_max / np.clip(rem, 1e-7, 1.0)) / max(0.05, temperature), -20.0, 20.0))
    cal_p = exp_d / (exp_d + (num_cls - 1))
    cal_r = (1.0 - cal_p) / (num_cls - 1)

    entropy = -(cal_p * np.log(np.clip(cal_p, 1e-7, 1.0)) + (num_cls - 1) * cal_r * np.log(np.clip(cal_r, 1e-7, 1.0)))
    aleatoric_norm = (entropy / np.log(num_cls)).astype(np.float32)  # [0, 1]

    if warped_prev_labels is not None and warped_prev_valid is not None:
        disagree = warped_prev_valid & (warped_prev_labels != anchor_labels)
        epistemic_bev = disagree.mean(axis=2).astype(np.float32)
        epistemic_rate = float(disagree.sum() / max(1, int(warped_prev_valid.sum())))
    else:
        epistemic_bev = np.zeros(anchor_labels.shape[:2], dtype=np.float32)
        epistemic_rate = 0.0

    aleatoric_bev = aleatoric_norm.max(axis=2)
    return dict(
        mean_aleatoric_entropy=round(float(aleatoric_norm.mean()), 5),
        p95_aleatoric_entropy=round(float(np.percentile(aleatoric_norm, 95)), 5),
        temporal_disagreement_rate=round(epistemic_rate, 5),
        _aleatoric_bev=aleatoric_bev,
        _epistemic_bev=epistemic_bev,
    )
