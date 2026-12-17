"""Causal source gating, Gaussian motion and supervised temporal losses."""
from unittest.mock import Mock

import numpy as np
import pytest

from tools.forecasting import kinematic_priors as priors
from tools.forecasting.gaussian_splat import (
    DynamicGaussian3D, extract_moving_gaussians, splat_gaussians_to_horizon,
)


@pytest.mark.parametrize('box,radar,history,expected', [
    ((0, 0), (2, .9), (0, 0), 0),      # Radar alone cannot move parked cars.
    ((2, .54), (0, 0), (0, 0), 0),
    ((2, .55), (0, 0), (0, 0), 1.7),   # Shrunk single source.
    ((0, 0), (0, 0), (2, .8), 2),
    ((2, .38), (2, .3), (0, 0), 2),
    ((2, .38), (-2, .3), (0, 0), 0),
    ((2, .38), (0, 0), (2, .6), 2),
    ((0, 0), (-2, .3), (-2, .6), -2),
    ((0, 0), (2, .29), (2, .6), 0),
    ((2, .4), (3, .5), (4, .7), (2*.68 + 3*.5 + 4*.77) / 1.95),
])
def test_source_consensus(monkeypatch, box, radar, history, expected):
    def source(pair):
        speed, confidence = pair
        return np.array([[[speed]], [[0]]], dtype='f'), np.array([[confidence]], dtype='f')

    monkeypatch.setattr(priors, 'estimate_history_cluster_flow_bev', Mock(return_value=source(history)))
    monkeypatch.setattr(priors, 'extract_radar_doppler_bev', Mock(return_value=source(radar)))
    detector = Mock()
    detector.extract_bev.return_value = source(box)
    labels = np.full((3, 1, 1, 1), 4, dtype='B')
    result = priors.build_causal_prior(
        labels, np.ones_like(labels), labels > 0, (0, 500000, 1000000), 1000000,
        {'sample_token': 'anchor'}, detector, materialize_3d=False)
    detector.extract_bev.assert_called_once_with('anchor', 1000000)
    np.testing.assert_allclose(result.fused_flow_bev[:, 0, 0], [expected, 0], atol=1e-6)
    np.testing.assert_allclose(result.rel_times_s, [-1, -.5, 0])
    assert result.prior_logits.size == result.prior_flow_3d.size == 0


@pytest.mark.parametrize('label,cells,speed,count', [
    (4, 1, 2, 0), (4, 2, 1.24, 0), (4, 2, 1.25, 1), (7, 1, 2, 1),
    (2, 1, 2, 1), (6, 1, 2, 1), (11, 2, 10, 0), (255, 2, 10, 0),
])
def test_dynamic_clusters(label, cells, speed, count):
    labels = np.full((cells, 1, 1), label, dtype='B')
    prob = np.array([.25, .75])[:cells, None, None]
    flow = np.zeros((2, cells, 1))
    flow[1] = -speed
    result = extract_moving_gaussians(labels, prob, flow, bounds=(0, 0, 0))
    assert len(result) == count
    if result:
        g = result[0]
        assert (g.voxel_count, g.class_id) == (cells, label)
        np.testing.assert_allclose(g.mean_xyz, [.625 if cells == 2 else .25, .25, .25])
        np.testing.assert_allclose(g.velocity_xy, [0, -speed])
        assert np.all(g.std_xyz >= .45)


@pytest.mark.parametrize('dt', [.5, 1., 1.5])
@pytest.mark.parametrize('velocity', [(2, 0), (0, -2), (-2, 2), (100, 0)])
def test_splat_metric_displacement_and_clipping(dt, velocity):
    grid = (17, 17, 5)
    logits = np.zeros((*grid, 17), dtype='f')
    flow = np.zeros((*grid, 3), dtype='f')
    g = DynamicGaussian3D(7, np.array([4.25, 4.25, 1.25]), np.full(3, .45),
                          np.array(velocity), .8, 4)
    splat_gaussians_to_horizon([g], dt, logits, flow, bounds=(0, 0, 0), grid=grid)
    if velocity[0] == 100:
        assert not logits.any() and not flow.any()
        return
    idx = (8 + int(2*dt*velocity[0]), 8 + int(2*dt*velocity[1]), 2)
    assert logits[idx + (7,)] == pytest.approx(2.6 * .8)
    np.testing.assert_array_equal(flow[idx], [*velocity, 0])
    assert not np.delete(logits, 7, axis=-1).any()
    assert not flow[logits[..., 7] == 0].any()


@pytest.mark.parametrize('dynamic,static', [(True, False), (False, True), (True, True), (False, False)])
def test_temporal_loss_validity_and_gradient(dynamic, static):
    torch = pytest.importorskip('torch')
    from tools.forecasting.temporal_model import temporal_multitask_loss

    labels = torch.tensor([4, 11, 255]).view(1, 1, 1, 1, 3)
    logits = torch.zeros((*labels.shape, 17), requires_grad=True)
    flow = torch.tensor([[3., 4., 0.], [-1., 2., 0.], [90., 90., 90.]]).view(
        *labels.shape, 3).requires_grad_()
    loss, stats = temporal_multitask_loss(logits, flow, labels, torch.zeros_like(flow),
                                           (labels == 4) & dynamic, (labels == 11) & static)
    assert stats['ce'] == pytest.approx(np.log(17))
    assert stats['flow_dyn'] == pytest.approx(6.3 if dynamic else 0)
    assert stats['flow_stat'] == pytest.approx(3 if static else 0)
    loss.backward()
    assert not logits.grad[labels == 255].any()
    if dynamic or static:
        assert not flow.grad[labels == 255].any()
