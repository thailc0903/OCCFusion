"""Tiny, deterministic analytic evals. No nuScenes files or predictions needed."""
from itertools import product

import numpy as np
import pytest

from tools import evaluate_occupancy as occ
from tools.evaluate_detection import predicted_attribute
from tools.forecasting import evaluation, geometry
from tools.forecasting.flow_gt import FlowMetricsAccumulator, HorizonFlowTarget
from tools.forecasting.kinematic_priors import fast_warp_grid


@pytest.mark.parametrize('label', range(1, 17), ids=occ.CLASS_NAMES[1:])
@pytest.mark.parametrize('mistake', ['false_positive', 'false_negative', 'semantic_swap', 'ignored'])
def test_per_class_error_accounting(label, mistake):
    other = label % 16 + 1
    gt, pred, iou, miou = {
        'false_positive': (0, label, .5, .5/16),
        'false_negative': (label, 0, .5, .5/16),
        'semantic_swap': (label, other, 1., .5/16),
        'ignored': (255, label, 1., 1/16),
    }[mistake]
    summary = occ.summarize(occ.confusion_statistics([label, pred], [label, gt]))
    assert summary['occupancy_iou'] == iou
    assert summary['semantic_miou'] == miou
    assert summary['valid_voxel_count'] == 1 + int(gt != 255)
    assert summary['per_class_semantic'][label-1]['intersection'] == 1


@pytest.mark.parametrize('unknown_rate', [0., .1, .75, 1.])
@pytest.mark.parametrize('n_classes', [2, 5, 17])
@pytest.mark.parametrize('shape', [(2, 3, 1), (3, 5, 7), (11, 13, 3)])
def test_independent_set_iou_oracle(unknown_rate, n_classes, shape):
    rng = np.random.default_rng(9283)
    pred = rng.integers(0, n_classes, shape, dtype='B')
    gt = rng.integers(0, n_classes, shape, dtype='B')
    inside = rng.random(shape) >= .12
    known = rng.random(shape) >= unknown_rate
    gt[~(inside & known)] = 255
    matrix = evaluation.statistics(pred, gt, inside, known)
    result = occ.summarize(matrix)
    valid = {i for i, g in enumerate(gt.flat) if g != 255}

    def jaccard(labels):
        p = {i for i in valid if pred.flat[i] in labels}
        g = {i for i in valid if gt.flat[i] in labels}
        return len(p & g) / max(len(p | g), 1)

    assert result['valid_voxel_count'] == len(valid)
    assert result['occupancy_iou'] == jaccard(set(range(1, 17)))
    expected = [jaccard({i}) for i in range(1, 17)]
    assert [c['iou'] for c in result['per_class_semantic']] == expected
    assert result['semantic_miou'] == pytest.approx(sum(expected)/16)


@pytest.mark.parametrize('yaw', [0, 30, 90, 180, -60])
@pytest.mark.parametrize('offset', [(0, 0, 0), (.5, 0, 0), (-.5, .5, -1), (0, 0, 1), (20, 0, 0)])
def test_vectorized_warp_matches_chunked_reference(yaw, offset):
    grid = (8, 6, 4)
    space = dict(grid=grid, bounds=(-2, -1.5, -2, 2, 1.5, 2), voxel_size=(.5, .5, 1.))
    rng = np.random.default_rng(21)
    labels = rng.integers(0, 17, grid, dtype='B')
    labels[1:3] = 255
    indices = np.arange(np.prod(grid), dtype='B').reshape(grid)
    transform = np.eye(4)
    c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
    transform[:2, :2] = [[c, -s], [s, c]]
    transform[:3, 3] = offset
    expected = geometry.pull_labels(labels, transform, chunk_size=13, **space)
    result, probs = fast_warp_grid(labels, transform, indices/200, fill_prob=-1, **space)
    for key in ('labels', 'known', 'in_bounds', 'valid'):
        np.testing.assert_array_equal(getattr(result, key), getattr(expected, key))
    # Encode the source voxel address as probability to catch axis swaps.
    for dest in product(*(range(n) for n in grid)):
        xyz = geometry.centres(dest, space['bounds'], space['voxel_size'])
        xyz = transform[:3, :3].T @ (xyz - offset)
        src = np.floor((xyz - space['bounds'][:3]) / space['voxel_size']).astype(int)
        inside = np.all((src >= 0) & (src < grid))
        value = indices[tuple(src)] / 200 if inside else -1
        assert probs[dest] == pytest.approx(value)


@pytest.mark.parametrize('speed,moving', [(0, False), (.499, False), (.5, True), (4, True)])
@pytest.mark.parametrize('error,epe,bev', [
    ((0, 0, 0), 0, 0), ((0, 0, 2), 2, 0), ((3, -4, 12), 13, 5), ((-3, 4, 0), 5, 5),
])
def test_epe_units_masks_and_pooling(monkeypatch, speed, moving, error, epe, bev):
    shape = (2, 2, 1)
    monkeypatch.setattr(occ, 'GRID', shape)
    acc = FlowMetricsAccumulator()
    # Unequal valid counts across horizons detect accidental averaging of means.
    gt = np.zeros((*shape, 3), 'f')
    gt[..., 0] = speed
    pred = np.stack([gt + np.multiply(error, factor) for factor in [1, 2, 3]])
    targets = []
    for index, h in enumerate(acc.horizons_us):
        mask = np.arange(4).reshape(shape) <= index
        targets.append(HorizonFlowTarget(h, .5, gt, mask, np.zeros_like(mask), 1))
    acc.update(pred, targets, [])
    summary = acc.summarize()
    assert summary['pooled_dynamic_voxel_count'] == 6
    assert summary['pooled_dynamic_epe_mps'] == pytest.approx(epe * 14/6)
    assert summary['pooled_dynamic_epe_bev_mps'] == pytest.approx(bev * 14/6)
    assert summary['pooled_moving_voxel_count'] == (6 if moving else 0)
    assert summary['pooled_stationary_dynamic_voxel_count'] == (0 if moving else 6)
    assert summary['pooled_static_epe_mps'] is summary['ADE_m'] is summary['FDE_m'] is None


@pytest.mark.parametrize('name,slow,fast', [
    ('car', 'vehicle.parked', 'vehicle.moving'), ('truck', 'vehicle.parked', 'vehicle.moving'),
    ('trailer', 'vehicle.parked', 'vehicle.moving'), ('bus', 'vehicle.stopped', 'vehicle.moving'),
    ('construction_vehicle', 'vehicle.parked', 'vehicle.moving'),
    ('pedestrian', 'pedestrian.standing', 'pedestrian.moving'),
    ('bicycle', 'cycle.without_rider', 'cycle.with_rider'),
    ('motorcycle', 'cycle.without_rider', 'cycle.with_rider'),
    ('traffic_cone', '', ''), ('barrier', '', ''),
])
def test_detection_attribute_speed_threshold(name, slow, fast):
    assert predicted_attribute(name, (0, -.2)) == slow
    assert predicted_attribute(name, (-.12, .16)) == slow
    assert predicted_attribute(name, (-.12, .161)) == fast
