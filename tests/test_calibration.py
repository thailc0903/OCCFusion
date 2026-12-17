"""Independent probability, calibration and uncertainty references."""
import math

import numpy as np
import pytest

from tools.calibration import conformal_uq as uq


@pytest.mark.parametrize('classes', [2, 3, 17])
@pytest.mark.parametrize('temperature', [.5, 1., 1.65, 4.])
def test_reconstruct_probabilities(classes, temperature):
    labels = np.arange(classes)
    confidence = np.linspace(.55, .99, classes)
    expected = np.repeat(((1-confidence) / (classes-1))[:, None], classes, axis=1)
    np.fill_diagonal(expected, confidence)
    expected **= 1 / temperature
    expected /= expected.sum(axis=1, keepdims=True)
    actual = uq.reconstruct_soft_probs(labels, confidence, classes, temperature)
    np.testing.assert_allclose(actual, expected, atol=2e-7)
    np.testing.assert_array_equal(actual.argmax(axis=-1), labels)
    np.testing.assert_allclose(actual.sum(axis=-1), 1., atol=3e-7)


@pytest.mark.parametrize('bins', [1, 2, 4, 15])
def test_reliability_bins_and_weighting(bins):
    conf = np.array([.125, .25, .5, .5, .75, .875, .875])
    correct = np.array([0, 1, 0, 1, 0, 1, 1])
    result = uq.compute_calibration_metrics(conf, correct, bins)
    counts = [0]*bins
    diff = [0.]*bins
    for p, y in zip(conf, correct):
        counts[int(p*bins)] += 1
        diff[int(p*bins)] += p-y
    assert [b['count'] for b in result['bins']] == counts
    assert result['ece'] == pytest.approx(sum(map(abs, diff))/7, abs=1e-6)
    assert result['brier_top1'] == pytest.approx(sum((conf-correct)**2)/7, abs=1e-6)
    nll = -sum(math.log(p if y else 1-p) for p, y in zip(conf, correct))/7
    assert result['nll_top1'] == pytest.approx(nll, abs=1e-6)


def test_empty_and_extreme_confidence():
    empty = uq.compute_calibration_metrics([], [])
    assert empty['sample_count'] == 0 and empty['bins'] == []
    assert empty['ece'] is empty['nll_top1'] is empty['brier_top1'] is None
    extreme = uq.compute_calibration_metrics([0, 1], [1, 0])
    assert extreme['nll_top1'] == pytest.approx(-math.log(1e-6), abs=1e-6)


@pytest.mark.parametrize('accuracy,expected', [(0, 4.), (.5, 2.), (.9, 1.), (1, .5)])
def test_nll_optimized_temperature(accuracy, expected):
    result = uq.fit_temperature_scaling(np.full(100, .9), np.arange(100) < accuracy*100,
                                        grid_t=np.array([.5, 1., 2., 4.]))
    assert result['fitted_temperature'] == expected
    assert result['after']['nll_top1'] <= result['before']['nll_top1']


@pytest.mark.parametrize('ignored', [False, True])
def test_conformal_coverage_groups_and_gt_mask(ignored):
    labels = np.array([0, 4, 7, 11, 1, 8, 0], dtype='B')
    gt = np.array([0, 4, 0, 11, 1, 8, 255], dtype='B')
    if ignored:
        gt.fill(255)
    prob = np.full(labels.shape, .8)
    cal = uq.HierarchicalConformalCalibrator()
    report = cal.fit(labels, prob, gt)
    assert report['calibration_counts'] == (dict(free=0, dynamic=0, static=0) if ignored
                                             else dict(free=2, dynamic=1, static=3))
    # Fixed thresholds for a separate held-out prediction.
    cal = uq.HierarchicalConformalCalibrator(q_free=.5, q_dynamic=.5, q_static=.5, q_occupied_geo=.5)
    result = cal.predict_sets_and_verify(labels, prob, gt)
    np.testing.assert_array_equal(result['_conformal_dynamic_mask'], [0, 1, 1, 0, 0, 0, 0])
    np.testing.assert_array_equal(result['_conformal_occupied_mask'], labels != 0)
    if ignored:
        assert all(result['empirical_coverage_'+key] is None for key in ('overall', 'dynamic', 'geo_occupied'))
    else:
        assert result['empirical_coverage_overall'] == pytest.approx(5/6, abs=1e-5)
        assert result['empirical_coverage_dynamic'] == result['empirical_coverage_geo_occupied'] == 1
    assert 'empirical_coverage_overall' not in cal.predict_sets_and_verify(labels, prob)


@pytest.mark.parametrize('temperature', [.5, 1., 2.])
def test_entropy_and_warped_disagreement(temperature):
    labels = np.array([[[0, 4], [7, 11]]])
    conf = np.array([[[.6, .7], [.8, .9]]])
    previous = np.array([[[4, 4], [0, 11]]])
    valid = np.array([[[True, True], [False, True]]])
    result = uq.compute_uncertainty_maps(labels, conf, previous, valid, temperature)
    p = uq.reconstruct_soft_probs(labels, conf, temperature=temperature)
    entropy = -(p*np.log(p)).sum(axis=-1)/np.log(17)
    np.testing.assert_allclose(result['_aleatoric_bev'], entropy.max(axis=2), atol=1e-6)
    np.testing.assert_array_equal(result['_epistemic_bev'], [[.5, 0.]])
    assert result['temporal_disagreement_rate'] == pytest.approx(1/3, abs=1e-5)
