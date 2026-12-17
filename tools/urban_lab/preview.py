"""Low-cost causal LiDAR preview for recorded streams. No semantic model required."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from tools import evaluate_occupancy as occ

ROOT = Path(__file__).resolve().parents[2]
UNKNOWN, CLEAR_RAY, HIT, SHADOW = range(4)


class RayPreview:
    """200 x 200 BEV in LIDAR_TOP coordinates. Unobserved sectors stay unknown."""

    def __init__(self, sectors=720):
        self.sectors = sectors
        axis = (np.arange(200, dtype='f') + .5) * .5 - 50.
        x, y = np.meshgrid(axis, axis, indexing='ij')
        self.radius = np.hypot(x, y)
        self.angle = self.bins(x, y)
        self.last_us = None

    def bins(self, x, y):
        return (np.arctan2(y, x) * (self.sectors / (2*np.pi))).round().astype(int) % self.sectors

    def update(self, xyz, timestamp_us):
        if self.last_us is not None and timestamp_us <= self.last_us:
            raise ValueError('Out-of-order sensor sample')
        if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
            raise ValueError('Expected finite LiDAR points')
        self.last_us = timestamp_us
        x, y, z = xyz.T
        r = np.hypot(x, y)
        valid = (r >= 1.5) & (r < 50.) & (z >= -2.5) & (z < 2.)
        # Coarse height band relative to sensor origin, not a learned ground estimator.
        obstacle = valid & (z > -1.25)
        bins = self.bins(x, y)
        nearest = np.full(self.sectors, np.inf, 'f')
        farthest = np.zeros(self.sectors, 'f')
        np.minimum.at(nearest, bins[obstacle], r[obstacle])
        np.maximum.at(farthest, bins[valid], r[valid])
        state = np.zeros((200, 200), 'B')
        surface = nearest[self.angle]
        clear = (self.radius >= 1.5) & (self.radius + .5 < np.minimum(farthest[self.angle], surface))
        state[clear] = CLEAR_RAY
        state[(self.radius > surface + .5) & (self.radius < 50)] = SHADOW
        # A return and the centre of its 0.5 m cell can fall in different
        # angular bins. Resolve conflicts using the measured ray, with shadow
        # taking precedence over a neighbouring clear ray.
        behind = valid & (r > nearest[bins] + .5)
        bx, by = np.floor((xyz[behind, :2]+50)*2).astype(int).T
        state[np.clip(bx, 0, 199), np.clip(by, 0, 199)] = SHADOW
        ix, iy = np.floor((xyz[obstacle, :2] + 50) * 2).astype(int).T
        np.clip(ix, 0, 199, out=ix)
        np.clip(iy, 0, 199, out=iy)
        state[ix, iy] = HIT
        return state


def replay(data, out):
    start = perf_counter()
    preview = RayPreview()
    setup_ms = (perf_counter()-start)*1000
    records, frames = [], []
    for item in data:
        start = perf_counter()
        path = ROOT / 'data/nuscenes' / item['lidar_filename']
        xyz = np.fromfile(path, dtype='<f4').reshape(-1, 5)[:, :3]
        t = perf_counter()
        state = preview.update(xyz, item['reference_timestamp_us'])
        stop = perf_counter()
        frames.append(state)
        records.append(dict(scene=item['scene'], frame_index=item['frame_index'], token=item['sample_token'],
                            kernel_ms=(stop-t)*1000, with_io_ms=(stop-start)*1000))
    # Offline evaluation never feeds GT to the streaming function.
    intersection = union = observed = total = missed_unknown = 0
    for item, state in zip(data, frames):
        gt = occ.sparse_to_dense(np.load(item['gt_path'], allow_pickle=False))[0][:, :, 4:14]
        positive = np.isin(gt, [1,2,3,4,5,6,7,8,9,10,15,16]).any(axis=2)
        known = positive | (gt != 255).all(axis=2)
        seen = (state == HIT) | (state == CLEAR_RAY)
        observed += int((known & seen).sum())
        total += int(known.sum())
        intersection += int((positive & (state == HIT)).sum())
        union += int((known & (positive | (state == HIT))).sum())
        missed_unknown += int((positive & ~seen).sum())
    report = dict(analysis_only_no_vehicle_control=True, review_status='pending_engineer_review',
                  downstream_allowed=False, source='LIDAR_TOP replay', setup_ms=setup_ms,
                  first_frame_ms=records[0]['with_io_ms'], frames=records,
                  binary_bev_obstacle_iou=intersection / union if union else None,
                  observed_fraction=observed/total if total else None, unknown_positive_cells=missed_unknown)
    for name in ('kernel_ms', 'with_io_ms'):
        values = [r[name] for r in records[1:]]
        report[name] = dict(zip(('median','p95'), np.percentile(values, [50,95]).tolist()))
    out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(out/'visibility.npz', states=np.stack(frames))
    (out/'preview.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    print({k:v for k,v in report.items() if k != 'frames'})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=ROOT/'work_dirs/benchmark_mini_val/manifest.json')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    replay(json.loads(args.manifest.read_bytes())['frames'], args.out)
