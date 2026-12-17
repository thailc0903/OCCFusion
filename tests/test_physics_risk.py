"""CPU fixtures in metres, seconds and native LiDAR XYZ."""
import numpy as np
import pytest

from tools.verification import physics_guard as guard
from tools.risk.risk_field import (
    compute_occlusion_shadow_map, compute_rss_envelope, evaluate_counterfactual_trajectories,
)


@pytest.mark.parametrize('points,status', [
    ([], 'skipped_no_lidar'), ([[4, 1]], 'skipped_no_lidar'),
    ([[2.49, 0, 0], [48.01, 0, 0]], 'skipped_no_valid_rays'),
    ([[2.5, 0, 0], [48, 0, 0]], 'checked'),
])
def test_ray_range_limits(points, status):
    report = guard.ray_casting_free_space_check(np.zeros((200, 200, 16), 'B'), points)
    assert report['status'] == status
    assert report['ray_count'] == (2 if status == 'checked' else 0)
    assert report['violation_voxels'] == 0


@pytest.mark.parametrize('label,violation', [
    (0, False), (11, False), (13, False), (14, False), (255, False),
    (4, True), (7, True), (15, True),
])
def test_ray_excludes_hit_and_counts_unique_voxels(label, violation):
    labels = np.zeros((200, 200, 16), 'B')
    labels[110, 100, 10] = label
    labels[119:123, 100, 10] = 4
    labels.setflags(write=False)
    result = guard.ray_casting_free_space_check(labels, [[10, 0, 0]] * 20, max_rays=3)
    assert result['ray_count'] == 3
    assert result['violation_voxels'] == int(violation)
    assert result['violation_bev_mask'][110, 100] == violation
    assert result['violation_rate'] == int(violation) / result['traversed_air_voxels']


@pytest.mark.parametrize('ground', [11, 13, 14])
@pytest.mark.parametrize('height,support,expected', [(4, 0, 0), (5, 0, 1), (6, 15, 0)])
def test_floating_and_supported_voxels(ground, height, support, expected):
    labels = np.zeros((4, 4, 16), 'B')
    labels[:, :, 4] = ground
    labels[2, 1, 4+height] = 7
    labels[2, 1, 1+height] = support
    result = guard.ground_and_floating_check(labels)
    assert result['estimated_ground_z_index'] == 4
    assert result['floating_violation_voxels'] == expected
    assert result['dynamic_voxels'] == 1


@pytest.mark.parametrize('score,name,x,label,checked,missing,unboxed', [
    (.349, 'car', 0, 4, 0, 0, 1), (.35, 'car', 0, 4, 1, 0, 0),
    (.8, 'pedestrian', 0, 255, 1, 1, 0), (.9, 'car', 10, 4, 1, 1, 1),
    (.9, 'car', 100, 4, 0, 0, 1), (.9, 'barrier', 0, 4, 0, 0, 1),
])
def test_detection_against_occupancy(score, name, x, label, checked, missing, unboxed):
    labels = np.zeros((200, 200, 16), 'B')
    labels[100, 100, 10] = label
    box = dict(center=[x, 0, 0], dimensions=[2, 1, 2], label=0, score=score)
    result = guard.cross_modal_consistency_check(labels, [box], [name])
    assert result['checked_dynamic_boxes'] == checked
    assert result['det_without_occ_count'] == missing
    assert result['occ_without_det_bev_cells'] == unboxed


@pytest.mark.parametrize('label,limit', [(2, 15), (3, 30), (4, 35), (5, 18), (6, 30), (7, 6), (9, 30), (10, 30)])
def test_speed_tolerance_inclusive(label, limit):
    labels = np.array([label, label, 11, 15, 255])
    flow = np.zeros((5, 3))
    flow[:, 1] = [-limit-.5, limit+.51, .25, -.26, 100]
    result = guard.kinematic_feasibility_check(labels, flow)
    assert result['speed_limit_violation_voxels'] == result['static_flow_violation_voxels'] == 1
    assert result['speed_limit_violation_rate'] == result['static_flow_violation_rate'] == .5


@pytest.mark.parametrize('count,edge,drift', [(99, 0, False), (120, 0, False), (120, 53, True)])
def test_camera_edge_alignment(count, edge, drift):
    # A +2 degree rotation projects y from 50 to 53 pixels.
    points = np.tile([10., 0., 5.], (count, 1))
    camera = np.zeros((100, 150))
    camera[edge:] = 255
    projection = np.array([[50., 0., 0., 0.], [0., 50., 50., 0.], [0., 0., 1., 0.]])
    report = guard.extrinsic_calibration_drift_check(points, {'front': camera}, {'front': projection})
    assert report['status'] == ('skipped' if count < 100 else 'checked')
    assert report['drift_detected'] == drift
    if drift:
        assert report['cameras']['front']['best_probe_yaw_deg'] == 2


def test_guard_missing_inputs_and_score_clipping():
    labels = np.full((2, 3, 16), 11, 'B')
    flow = np.ones((*labels.shape, 3))
    labels.setflags(write=False)
    flow.setflags(write=False)
    report = guard.run_all_physics_checks(labels, flow)
    for key in ('alg_3a_ray_casting', 'alg_3c_cross_modal', 'alg_3e_extrinsic_drift'):
        assert report[key]['status'] == 'skipped'
    assert report['composite_physics_violation_score'] == 1


@pytest.mark.parametrize('speed', [-3, 0, 2, 8, 20, 35])
def test_rss_distances(speed):
    result = compute_rss_envelope(speed)
    v = max(0, speed)
    assert result['ego_speed_mps'] == v
    assert result['rss_longitudinal_m'] == pytest.approx(max(4.26, .75*v + .5625 + (v+1.5)**2/9), abs=.00051)
    assert result['rss_lateral_half_width_m'] == pytest.approx(1.6 + .04*v)


@pytest.mark.parametrize('label', [0, 4, 11, 15, 255])
def test_shadow_is_behind_occluder(label):
    labels = np.zeros((200, 200, 16), 'B')
    labels[:, :, 4] = 11
    labels[110, 98:103, 7] = label
    shadow = compute_occlusion_shadow_map(labels)['_shadow_risk_bev']
    assert shadow[108, 100] == shadow[130, 100] == 0
    assert (shadow[114, 100] > .25) == (label in (4, 15))
    assert 0 <= shadow.min() <= shadow.max() <= .75


@pytest.mark.parametrize('direction', [(1, 0), (0, 1), (-1, 0), (0, -1)])
@pytest.mark.parametrize('step,score,level', [(0, .95, 'HIGH_RISK'), (1, .70, 'HIGH_RISK'), (2, .45, 'CAUTION')])
def test_first_collision_and_risk(direction, step, score, level):
    labels = np.zeros((3, 64, 64, 16), 'B')
    vx, vy = np.multiply(direction, 8)
    t = (step + 1) / 2
    labels[step, 32+int(vx*t*2), 32+int(vy*t*2), 6] = 7
    report = evaluate_counterfactual_trajectories(labels, (vx, vy), bounds=(-16, -16, -5))
    assert report['nominal_min_ttc_s'] == t
    assert report['nominal_risk_score'] == score and report['nominal_risk_level'] == level
    assert report['analysis_only_no_vehicle_control'] is True
    assert report['corridors']['keep_velocity']['steps'][step]['obstacle_cells'] == 1


@pytest.mark.parametrize('label', [0, 11, 12, 13, 14, 255])
def test_shadow_and_uncertainty_without_collision(label):
    labels = np.full((3, 16, 16, 16), label, 'B')
    ones = np.ones((16, 16))
    report = evaluate_counterfactual_trajectories(labels, (0, 0), ones, ones, bounds=(-4, -4, -5))
    assert report['nominal_min_ttc_s'] is None
    assert report['nominal_risk_score'] == .60
    assert report['nominal_risk_level'] == 'CAUTION'
    assert set(report['corridors']) == {'keep_velocity', 'gentle_brake', 'mild_lateral_offset'}
