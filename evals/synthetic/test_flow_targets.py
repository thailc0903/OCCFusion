"""Analytic rigid-body targets, track integration and Doppler velocity transforms."""
from types import SimpleNamespace

import numpy as np
import pytest

from tools import evaluate_occupancy as occ
from tools.forecasting import kinematic_priors
from tools.forecasting.flow_gt import (
    DynamicTrackGT, OrientedBox3D, build_window_flow_targets, rollout_track_from_flow,
)
from tools.forecasting.geometry import WarpedLabels, centres


@pytest.fixture(scope='module')
def voxel_centres():
    # A broadcastable grid of metric points, shared across synthetic boxes.
    indices = np.indices(occ.GRID, dtype=np.int16).transpose(1, 2, 3, 0)
    return centres(indices)


def scene(voxel_centres, velocity, *, times=(0, 500000, 1000000, 1500000),
          missing=None, rotate=False):
    velocity = np.array(velocity)
    origin = np.array([.25, .25, .25])
    boxes, targets = [], []
    for step, time in enumerate(times):
        center = origin + time/1e6 * velocity
        rotation = np.eye(3)
        if rotate and step:
            rotation[:2, :2] = [[0, -1], [1, 0]]
        box = OrientedBox3D('car', 4, center, np.array([2., 4., 2.]), rotation)
        boxes.append({} if step == missing else {'car': box})
        if not step:
            continue
        labels = np.zeros(occ.GRID, 'B')
        labels[0, 0, 1] = 11
        xyz = np.floor((center-occ.BOUNDS[:3])/.5).astype(int)
        labels[tuple(xyz)] = 4
        labels[tuple(xyz + [0, 1, 0])] = 4
        labels[tuple(xyz + [1, 0, 0])] = 11  # Static label inside a dynamic box.
        labels[tuple(xyz + [0, 0, 1])] = 255
        targets.append(WarpedLabels(labels, np.ones_like(labels, bool), labels != 255))
    index = SimpleNamespace(global_from_lidar=lambda _: np.eye(4),
                            lidar_timestamp_us=times.__getitem__, voxel_centres=voxel_centres,
                            boxes_in_anchor=lambda token, transform: boxes[token])
    return build_window_flow_targets(index, 0, [1, 2, 3], targets)


@pytest.mark.parametrize('velocity', [(0, 0, 0), (4, 0, 0), (-2, 2, 0), (0, 0, -1)])
@pytest.mark.parametrize('times', [(0, 500000, 1000000, 1500000), (0, 480000, 990000, 1510000)])
def test_rigid_translation_and_actual_time_intervals(voxel_centres, velocity, times):
    targets, tracks = scene(voxel_centres, velocity, times=times)
    track, = tracks
    np.testing.assert_allclose(track.step_dt_s, np.diff(times)/1e6)
    for i, target in enumerate(targets):
        assert target.matched_dynamic_instances == 1
        assert target.dynamic_valid.sum() == 2 and target.static_valid.sum() == 1
        assert target.static_valid[0, 0, 1]
        assert target.dt_step_s == pytest.approx(track.step_dt_s[i])
        np.testing.assert_allclose(target.flow_mps[target.dynamic_valid], [velocity, velocity], atol=1e-6)
        assert not target.flow_mps[~target.dynamic_valid].any()


def test_rigid_yaw_velocity_not_just_box_translation(voxel_centres):
    targets, _ = scene(voxel_centres, (0, 0, 0), rotate=True)
    # The point +0.5 m on Y was +0.5 m on X before the quarter turn.
    np.testing.assert_array_equal(targets[0].flow_mps[100, 101, 10], [-1., 1., 0.])
    assert not targets[0].flow_mps[100, 100, 10].any()
    assert not targets[1].flow_mps.any()


@pytest.mark.parametrize('missing', range(4))
def test_discontinuous_tracks_do_not_contribute_to_ade(voxel_centres, missing):
    targets, tracks = scene(voxel_centres, (2, 0, 0), missing=missing)
    assert not tracks
    assert [t.matched_dynamic_instances for t in targets] == [
        int(missing not in (i, i+1)) for i in range(3)]


@pytest.mark.parametrize('times', [(0, 0, 100, 200), (0, 100, 99, 200), (0, 100, 200, 200)])
def test_non_increasing_timestamps_rejected(voxel_centres, times):
    with pytest.raises(ValueError, match='Non-increasing'):
        scene(voxel_centres, (0, 0, 0), times=times)


@pytest.mark.parametrize('velocity', [(2, 0, 0), (-1, 1, 0), (0, 0, .5), (0, 0, 0)])
@pytest.mark.parametrize('masked', [True, False])
def test_track_integration_with_static_outliers(velocity, masked):
    dt = np.array([.48, .51, .52])
    shape = (24, 24, 12)
    track = DynamicTrackGT('car', 4, np.zeros(3), np.array([2., 4., 2.]),
                           np.eye(3), np.zeros((3, 3)), dt)
    flow = np.broadcast_to(velocity, (3, *shape, 3)).astype('f')
    labels = None
    if masked:
        labels = np.full((3, *shape), 11, 'B')
        labels[:, ::2, ::2] = 4
        flow[labels == 11] = 50
    path = rollout_track_from_flow(flow, track, labels, bounds=(-6, -6, -3), grid=shape)
    np.testing.assert_allclose(path, dt.cumsum()[:, None] * velocity, atol=1e-6)


@pytest.mark.parametrize('speed', [.8, .85, 3., -3.])
def test_radar_rotate_velocity_without_translation(monkeypatch, tmp_path, speed):
    pytest.importorskip('nuscenes')
    points = np.zeros((2, 18))
    points[:, 8] = speed
    points[1, 0] = 100  # Outside ROI.
    mat = np.eye(4)
    mat[:2, :2] = [[0, -1], [1, 0]]
    mat[:2, 3] = [1.25, -.75]
    path = tmp_path/'radar.pcd'
    monkeypatch.setitem(kinematic_priors._RADAR_PCD_CACHE, str(path), points)
    record = dict(timestamp_us=1000000, path=str(path), sensor_to_reference_lidar=mat)
    metadata = dict(sensors=dict(radar_sweeps={'RADAR_FRONT': [record]}))
    with pytest.raises(ValueError, match='Noncausal radar'):
        kinematic_priors.extract_radar_doppler_bev(metadata, 999999, root=tmp_path)
    flow, confidence = kinematic_priors.extract_radar_doppler_bev(metadata, 1000000, root=tmp_path)
    if abs(speed) < .85:
        assert not flow.any() and not confidence.any()
    else:
        np.testing.assert_allclose(flow[:, 102, 98], [0, speed])
        assert np.count_nonzero(confidence) == 5
        assert confidence[102, 98] > confidence[103, 98] > 0
