"""Per-modality corruption contracts and independent geometric-mean ensemble."""
import numpy as np
import pytest

from tools.benchmark_fusion_robustness import CONFIG_SPECS, SCENARIO_HEALTH_WEIGHTS
from tools.corruption.adverse_weather import (
    SUPPORTED_SCENARIOS, apply_synchronized_corruption, spatial_sensor_health_ensemble,
)


@pytest.mark.parametrize('option,value', [
    ('--configs', ''), ('--configs', 'CR,cr'), ('--configs', 'unknown'),
    ('--scenarios', ''), ('--scenarios', 'fog_s2,fog_s2'), ('--scenarios', 'bad'),
    ('--frames', '0'), ('--frames', '-1'), ('--seed', '-1'),
])
def test_invalid_benchmark_matrix_is_rejected_before_loading_models(monkeypatch, option, value):
    from tools.benchmark_fusion_robustness import main
    monkeypatch.setattr('sys.argv', ['benchmark', option, value])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2


@pytest.mark.parametrize('scenario,changed', [
    ('clean', ''), ('rain_s1', 'CLR'), ('rain_s2', 'CLR'), ('rain_s3', 'CLR'),
    ('fog_s2', 'CL'), ('cam_front_drop', 'C'), ('low_light_s2', 'C'),
    ('lidar_drop_50pct', 'L'), ('extrinsic_drift_2deg', 'M'),
])
def test_corruption_is_repeatable_and_isolated(scenario, changed):
    images = [np.full((48, 80, 3), 100 + i, 'B') for i in range(6)]
    rng = np.random.default_rng(42)
    lidar = rng.uniform(-30, 30, (1024, 5)).astype('f')
    radar = rng.uniform(-5, 5, (33, 8)).astype('f')
    matrices = [np.diag([50., 70., 1., 1.]) for _ in images]
    for arr in [*images, lidar, radar, *matrices]:
        arr.setflags(write=False)
    args = (images, lidar, radar, matrices, scenario)
    result = apply_synchronized_corruption(*args, seed=93)
    repeat = apply_synchronized_corruption(*args, seed=93)
    for key, src, out, again in zip('CLRM', args, result, repeat):
        np.testing.assert_array_equal(out, again)
        assert np.array_equal(src, out) == (key not in changed)
        for before, after in zip(src, out) if isinstance(src, list) else [(src, out)]:
            assert not np.shares_memory(before, after)
            assert before.dtype == after.dtype and np.isfinite(after).all()
    prov = result[-1]
    assert prov['input_mode'] == ('clean_real' if scenario == 'clean' else 'simulated_corruption')
    assert (prov['scenario'], prov['seed']) == (scenario, 93)
    np.testing.assert_array_equal(result[2][:, 2:], radar[:, 2:])
    if scenario == 'cam_front_drop':
        assert not result[0][0].any()
        np.testing.assert_array_equal(result[0][1:], images[1:])
    elif scenario == 'fog_s2':
        assert result[0][0][0].mean() > result[0][0][-1].mean() > 100
    elif scenario == 'low_light_s2':
        assert result[0][0].mean() < 50
    elif scenario == 'lidar_drop_50pct':
        assert 420 < len(result[1]) < 600
    elif scenario == 'extrinsic_drift_2deg':
        for before, after in zip(matrices, result[3]):
            rot = np.linalg.solve(before, after)
            np.testing.assert_allclose(rot.T @ rot, np.eye(4), atol=1e-12)
            assert np.degrees(np.arctan2(rot[1, 0], rot[0, 0])) == pytest.approx(2)


@pytest.mark.parametrize('scenario', SUPPORTED_SCENARIOS)
def test_empty_sensors(scenario):
    empty = np.empty((0, 5), dtype='f')
    imgs, lid, rad, matrices, _ = apply_synchronized_corruption([], empty, empty, [], scenario)
    assert imgs == matrices == []
    assert lid.shape == rad.shape == (0, 5)


def test_reject_unknown_scenario_and_empty_ensemble():
    with pytest.raises(ValueError, match='Unsupported scenario'):
        apply_synchronized_corruption([], [], [], [], 'unknown')
    with pytest.raises(ValueError, match='non-empty'):
        spatial_sensor_health_ensemble({})


@pytest.mark.parametrize('scenario', SUPPORTED_SCENARIOS)
@pytest.mark.parametrize('configs', [('CLR',), ('CL', 'CR'), ('CR', 'CL', 'CLR')])
def test_ensemble_against_dense_probability_product(scenario, configs):
    weights = SCENARIO_HEALTH_WEIGHTS[scenario]
    assert set(weights) == set(CONFIG_SPECS)
    pred = {}
    rng = np.random.default_rng(171)
    shape = (5, 4, 3)
    product = np.ones((*shape, 17))
    total = sum(weights[name] for name in configs)
    for name in configs:
        labels = rng.integers(0, 17, shape, dtype='B')
        confidence = rng.uniform(.1, .99, shape)
        pred[name] = labels, confidence
        p = np.where(labels[..., None] == np.arange(17), confidence[..., None],
                     (1 - confidence[..., None])/16)
        product *= p ** (weights[name]/total)
    expected = product / product.sum(axis=-1, keepdims=True)
    labels, confidence = spatial_sensor_health_ensemble(pred, weights)
    np.testing.assert_array_equal(labels, expected.argmax(axis=-1))
    np.testing.assert_allclose(confidence, expected.max(axis=-1), atol=1e-6)


def test_suppressed_sensor_cannot_override_consensus():
    pred = {'CR': (np.array([[[7]]]), np.array([[[.999]]])),
            'CL': (np.array([[[4]]]), np.array([[[.55]]]))}
    label, prob = spatial_sensor_health_ensemble(pred, {'CR': 0, 'CL': 1})
    assert label.item() == 4 and prob.item() == pytest.approx(.55)
