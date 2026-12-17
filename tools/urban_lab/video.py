"""Causal frame diagnostics and offline two-sided reconstruction of local clips."""
import argparse
import json
from pathlib import Path
from time import perf_counter, sleep

import cv2
import numpy as np

from tools.video_offline.reconstruct_video_4d import _load_frames, reconstruct_sequence_4d


def residual(prev, gray):
    """Estimate dominant image motion with LK + RANSAC. NaN means unverified."""
    unknown = np.full(gray.shape, np.nan, 'f')
    info = dict(verified=False, tracks=0)
    if prev is None or prev.shape != gray.shape:
        return unknown, info
    points = cv2.goodFeaturesToTrack(prev, 300, .015, 6)
    if points is None or len(points) < 12:
        return unknown, info
    dst, ok, _ = cv2.calcOpticalFlowPyrLK(prev, gray, points, None)
    if dst is None:
        return unknown, info
    back, good, _ = cv2.calcOpticalFlowPyrLK(gray, prev, dst, None)
    if back is None:
        return unknown, info
    valid = (ok & good).ravel().astype(bool) & (np.linalg.norm(back - points, axis=2).ravel() < 1.)
    info['tracks'] = int(valid.sum())
    if valid.sum() < 12:
        return unknown, info
    matrix, inliers = cv2.estimateAffinePartial2D(points[valid], dst[valid],
                                                  method=cv2.RANSAC, ransacReprojThreshold=2.)
    if matrix is None or inliers.mean() < .5 or not .8 < np.linalg.norm(matrix[0, :2]) < 1.25:
        return unknown, info
    size = gray.shape[::-1]
    aligned = cv2.warpAffine(prev.astype('f'), matrix, size, borderValue=float('nan'))
    delta = gray.astype('f') - aligned
    if np.isfinite(delta).mean() < .6:
        return unknown, info
    delta = np.abs(delta - np.nanmedian(delta))
    # Large scene cuts provide no reliable two-frame correspondence.
    if np.nanmedian(delta) > 35:
        return unknown, info
    info.update(verified=True, inlier_ratio=float(inliers.mean()), transform=matrix.tolist(),
                moving_pixel_count=int((delta > 24).sum()))
    return delta, info


class VideoStream:
    """One previous frame of state. Output units are pixels on 320 x 180."""
    def __init__(self):
        self.previous = self.time = None

    def update(self, rgb, seconds):
        if not np.isfinite(seconds) or (self.time is not None and seconds <= self.time):
            raise ValueError('Video timestamps must increase')
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        prev = None if self.time is None or seconds - self.time > 1. else self.previous
        result = residual(prev, gray)
        self.previous, self.time = gray, seconds
        return result


def frames(path, count, stride):
    if not path.is_file():
        raise ValueError('Expected a local video')
    cap = cv2.VideoCapture(str(path.resolve()))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not np.isfinite(fps) or fps <= 0:
            raise ValueError('Missing video or invalid FPS')
        for i in range(count * stride):
            ok, bgr = cap.read()
            if not ok:
                break
            if i % stride == 0:
                yield cv2.cvtColor(cv2.resize(bgr, (320,180)), cv2.COLOR_BGR2RGB), i / fps
    finally:
        cap.release()


def ground_intersections(calibration):
    """Ground-plane XY only, for a rectified pinhole image resized to 320x180."""
    k = np.asarray(calibration['K_320x180'],float)
    pose = np.asarray(calibration['ground_from_camera_m'],float)
    if (k.shape != (3,3) or pose.shape != (4,4) or not np.isfinite(k).all()
            or not np.isfinite(pose).all() or not np.allclose(k[2],[0,0,1])
            or min(k[0,0],k[1,1],pose[2,3]) <= 0
            or not np.allclose(pose[3],[0,0,0,1])
            or not np.allclose(pose[:3,:3].T@pose[:3,:3],np.eye(3),atol=1e-5)
            or not np.isclose(np.linalg.det(pose[:3,:3]),1)):
        raise ValueError('Invalid ground-plane calibration')
    y,x = np.indices((180,320))
    rays = np.stack([x,y,np.ones_like(x)],axis=-1) @ (pose[:3,:3]@np.linalg.inv(k)).T
    depth = np.divide(-pose[2,3],rays[...,2],out=np.full(x.shape,np.nan),where=rays[...,2]<-1e-4)
    points = rays[...,:2]*depth[...,None]
    points[np.linalg.norm(points,axis=-1)>50] = np.nan
    return (points + pose[:2,3]).astype('f')


def process(source, out, offline, replay_hz=None, calibration=None):
    if replay_hz is not None and (offline or not np.isfinite(replay_hz) or replay_hz <= 0):
        raise ValueError('Replay rate must be positive, finite and online only')
    out.mkdir(parents=True, exist_ok=False)
    stream = VideoStream()
    if calibration is not None:
        np.save(out/'ground_xy_m.npy',ground_intersections(calibration),allow_pickle=False)
    images, maps, rows = [], [], []
    start = perf_counter()
    previous = start
    source = iter(source)
    while True:
        # Schedule before decoding. Keep the source time for every motion estimate.
        if replay_hz is not None:
            due = start + len(rows) / replay_hz
            wait = due - perf_counter()
            if wait > 0:
                sleep(wait)
            previous = perf_counter()
        try:
            rgb, seconds = next(source)
        except StopIteration:
            break
        before = perf_counter()
        motion, info = stream.update(rgb, seconds)
        end = perf_counter()
        info.update(time_s=seconds, kernel_ms=(end-before)*1000, with_decode_ms=(end-previous)*1000)
        if replay_hz is not None:
            info.update(response_ms=(end-due)*1000, late=end > due + 1/replay_hz)
        rows.append(info)
        if offline:
            images.append(rgb)
            maps.append(motion)
        else:
            # No source images are persisted by the video preview.
            print(json.dumps(info), flush=True)
        previous = perf_counter()
    if len(rows) < 2:
        raise ValueError('Expected at least two frames')
    report = dict(mode='offline' if offline else 'online_replay', analysis_only_no_vehicle_control=True,
                  review_status='pending_engineer_review', downstream_allowed=False,
                  metric_depth=False, frames=rows, verified_pairs=sum(r['verified'] for r in rows),
                  first_frame_ms=rows[0]['with_decode_ms'],
                  decode_and_kernel_ms=dict(zip(('median','p95'),np.percentile(
                      [r['with_decode_ms'] for r in rows[1:]],[50,95]).tolist())))
    if replay_hz is not None:
        report['schedule'] = dict(hz=replay_hz, missed=sum(r['late'] for r in rows),
                                  response_ms_p95=float(np.percentile([r['response_ms'] for r in rows], 95)))
    if offline:
        # Only the offline path can look ahead. Future evidence never enters VideoStream.
        gray = [cv2.cvtColor(x, cv2.COLOR_RGB2GRAY) for x in images]
        for i in range(len(images)-1):
            backward, _ = residual(gray[i+1], gray[i])
            both = np.isfinite(maps[i]) & np.isfinite(backward)
            maps[i] = np.where(both, .5*(maps[i]+backward), np.fmax(maps[i],backward))
        dt = float(np.median(np.diff([r['time_s'] for r in rows])))
        result = reconstruct_sequence_4d(images, dt_s=dt, motion_maps=maps)
        np.savez_compressed(out/'pseudo4d.npz', labels=result['occupancy_labels'],
                            motion_pixels=np.stack(maps), observed=np.isfinite(maps))
        report.update(depth_backend='nonmetric_inverse_perspective_proxy', interval_s=dt,
                      static_voxels=result['static_voxels'], road_voxels=result['road_voxels'],
                      gaussian_proxies=result['gaussians_3d'])
    report['elapsed_s'] = perf_counter()-start
    if calibration is not None:
        report['ground_plane'] = dict(calibration=calibration,xy='ground_xy_m.npy',
                                      scope='z=0 intersections only, not object depth')
    (out/'video.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', type=Path)
    parser.add_argument('--calibration', type=Path, help='Rectified pinhole intrinsics and ground-from-camera JSON')
    parser.add_argument('--mode', choices=['online', 'offline'], required=True)
    parser.add_argument('--max-frames', type=int, default=32)
    parser.add_argument('--stride', type=int, default=1)
    parser.add_argument('--replay-hz', type=float, help='Schedule online decoding at a fixed rate, preserving clip timestamps')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.stride < 1 or args.max_frames < 2:
        parser.error('Expected positive stride and at least two frames')
    cv2.setNumThreads(1)
    if args.video:
        source = frames(args.video, args.max_frames, args.stride)
    else:
        if args.stride != 1 or args.mode == 'online':
            parser.error('Supply --video for online replay or a custom stride')
        args.frames_dir, args.dataroot, args.nuscenes_scene = None, 'data/nuscenes', 'scene-0103'
        source = ((frame, i*.5) for i, frame in enumerate(_load_frames(args)[0]))
    if args.replay_hz is not None and (args.mode != 'online' or not np.isfinite(args.replay_hz) or args.replay_hz <= 0):
        parser.error('--replay-hz requires a positive finite online rate')
    report = process(source, args.out, args.mode == 'offline', args.replay_hz,
                     json.loads(args.calibration.read_bytes()) if args.calibration else None)
    print(len(report['frames']), 'frames,', report['verified_pairs'], 'verified pairs')


if __name__ == '__main__':
    main()
