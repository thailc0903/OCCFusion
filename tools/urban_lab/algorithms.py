"""Pure NumPy stages, independent from model inference and offline scoring."""
from dataclasses import dataclass, field

import numpy as np

from tools.forecasting.flow_gt import DYNAMIC_CLASS_IDS

WEIGHTS = np.linspace(0, 1, 5)


def motion_bins(velocity):
    """Partition by observed prior speed only. GT never chooses a bin."""
    return np.digitize(np.linalg.norm(velocity[..., :2], axis=-1), [.5, 2.])


@dataclass
class FlowGate:
    """Fit a convex combination on dynamic training voxels by minimizing EPE."""
    errors: np.ndarray = field(default_factory=lambda: np.zeros((3, len(WEIGHTS))))
    counts: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.int64))

    def observe(self, base, learned, target):
        if base.shape != learned.shape or base.shape != target.shape or base.shape[-1] != 3:
            raise ValueError('Expected matching XYZ velocities')
        if not all(np.isfinite(x).all() for x in (base, learned, target)):
            raise ValueError('Invalid velocity')
        bins = motion_bins(base).ravel()
        self.counts += np.bincount(bins, minlength=3)
        for j, weight in enumerate(WEIGHTS):
            error = np.linalg.norm(base + weight * (learned - base) - target, axis=-1)
            self.errors[:, j] += np.bincount(bins, error.ravel(), minlength=3)

    def weights(self):
        # Ties and unseen bins fall back to the kinematic prior.
        return WEIGHTS[self.errors.argmin(axis=1)]

    def predict(self, labels, base, learned):
        if base.shape != learned.shape or base.shape != (*labels.shape, 3):
            raise ValueError('Flow does not match semantic grid')
        result = np.zeros_like(base)
        mask = np.isin(labels, DYNAMIC_CLASS_IDS)
        motion = base[mask]
        alpha = self.weights()[motion_bins(motion), None]
        result[mask] = motion + alpha * (learned[mask] - motion)
        return result


def evidence_score(labels, points):
    """Separate review candidates from alerts without changing model labels.

    A LiDAR hit, vulnerable road user or a coherent vertical surface supports
    the forecast. A single unconfirmed voxel still appears in manual review.
    """
    if labels.ndim != 4 or labels.shape[1:] != (200,200,16):
        raise ValueError('Expected T x 200 x 200 x 16')
    obstacles = np.isin(labels[...,4:14], [1,*DYNAMIC_CLASS_IDS,8,15,16])
    high = obstacles[...,3:8]
    vertical = (high[...,1:] & high[...,:-1]).any(axis=-1)
    vulnerable = np.isin(labels[...,4:14], (2,6,7,8)).any(axis=-1)
    return column_evidence(obstacles.any(axis=-1), vertical, vulnerable, points)


def column_evidence(occupied, vertical, vulnerable, points):
    """Score precomputed occupancy columns without reclassifying the same voxels."""
    hit = np.zeros((200,200), bool)
    if points is not None:
        if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
            raise ValueError('Expected finite XYZ')
        mask = ((points[:,2] >= -1.2) & (points[:,2] < 1.) &
                (np.abs(points[:,:2]) < 50).all(axis=1))
        x,y = np.floor(points[mask,:2]*2 + 100).astype(int).T
        hit[x.clip(0,199),y.clip(0,199)] = True
    # Count occupied cells within 0.5 m on each axis without wrapping the map.
    padded = np.pad(occupied,((0,0),(1,1),(1,1)))
    score = np.zeros_like(occupied,dtype='uint8')
    for i in range(3):
        for j in range(3):
            score += padded[:,i:i+200,j:j+200]
    score[hit[None] | vertical | vulnerable] = 10
    score[~occupied] = 0
    return score


def choose_threshold(samples):
    """Best FP count on train subject to losing at most 2% of detected positives."""
    rows = []
    for k in range(1,11):
        tp = sum(int(v >= k and gt) for v,gt in samples)
        fp = sum(int(v >= k and not gt) for v,gt in samples)
        rows.append(dict(threshold=k,tp=tp,fp=fp))
    good = [r for r in rows if r['tp'] >= .98*rows[0]['tp']]
    selected = min(good,key=lambda r:(r['fp'],-r['tp'],r['threshold'])) if rows[0]['tp'] else rows[0]
    return dict(threshold=selected['threshold'],grid=rows,samples=len(samples))


def conservative_alerts(labels, support):
    """Keep vulnerable classes and direct evidence, demote isolated returns."""
    if labels.shape != (*support.shape,16):
        raise ValueError('Mismatched support grid')
    protected = np.isin(labels[...,4:14], [2,6,7,8]).any(axis=-1)
    return (support >= 2) | (protected & (support > 0))


def oriented_exposure(labels, ego_xy, shadow, uncertain, times=(.5, 1., 1.5), confirmed=None):
    """Intersect each future obstacle map with a constant-velocity ego footprint.

    Uses LIDAR_TOP x,y and cell centres. Returns evidence, never a driving decision.
    Shadow and uncertainty describe the current anchor, not future probabilities.
    """
    if labels.shape != (len(times), 200, 200, 16) or shadow.shape != (200, 200) or uncertain.shape != shadow.shape:
        raise ValueError('Expected SurroundOcc grid')
    occupied = np.isin(labels[..., 4:14], [1, *DYNAMIC_CLASS_IDS, 8, 15, 16]).any(axis=-1)
    return column_exposure(occupied,ego_xy,shadow,uncertain,times,confirmed)


def column_exposure(occupied,ego_xy,shadow,uncertain,times=(.5,1.,1.5),confirmed=None):
    """Intersect precomputed obstacle columns and the future footprint."""
    if occupied.shape!=(len(times),200,200) or shadow.shape!=(200,200) or uncertain.shape!=shadow.shape:
        raise ValueError('Expected occupancy columns')
    velocity = np.asarray(ego_xy, float)
    if velocity.shape != (2,) or not np.isfinite(velocity).all():
        raise ValueError('Invalid ego velocity')
    speed = np.linalg.norm(velocity)
    hx, hy = velocity / speed if speed >= .3 else (0., 1.)
    axis = (np.arange(200) + .5) * .5 - 50.
    if confirmed is not None and (confirmed.shape != occupied.shape or (confirmed & ~occupied).any()):
        raise ValueError('Alerts must be a subset of raw detections')
    steps, footprint = [], np.zeros((200, 200), bool)
    for index,(t, obstacles) in enumerate(zip(times, occupied)):
        x = axis[:, None] - t * velocity[0]
        y = axis[None, :] - t * velocity[1]
        inside = (np.abs(x * hx + y * hy) <= 2.35) & (np.abs(-x * hy + y * hx) <= 1.05)
        footprint |= inside
        steps.append(dict(horizon_s=t, cells=int(inside.sum()), hits=int((inside & obstacles).sum()),
                          alert_hits=int((inside & confirmed[index]).sum()) if confirmed is not None else None,
                          uncertain_anchor_cells=int((inside & uncertain).sum()),
                          shadow_max=float(shadow[inside].max(initial=0))))
    return dict(steps=steps, first_overlap_s=next((s['horizon_s'] for s in steps if s['hits']), None),
                first_alert_s=next((s['horizon_s'] for s in steps if s['alert_hits']),None),
                outside_grid=any(not s['cells'] for s in steps)), footprint


def exact_set_size(labels, prob, calibrator):
    """Count each of 17 candidate labels exactly once under the top-1 approximation."""
    p = np.clip(prob.astype(float), 1 / 17 + 1e-4, .9999)
    odds = np.exp(np.clip(np.log(16 * p / (1 - p)) / calibrator.temperature, -20, 20))
    top, other = odds / (odds + 16), 1 / (odds + 16)
    dyn = np.isin(labels, DYNAMIC_CLASS_IDS)
    free = labels == 0
    size = np.zeros(labels.shape, np.uint8)
    for mask, count, q in [(free, 1, calibrator.q_free), (dyn, 8, calibrator.q_dynamic),
                           (~(free | dyn), 8, calibrator.q_static)]:
        size += mask & (1 - top <= q)
        size += (count - mask.astype(np.uint8)) * (1 - other <= q)
    return size
