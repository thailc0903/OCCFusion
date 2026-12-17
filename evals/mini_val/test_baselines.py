"""Replay the recorded mini_val baselines on CPU. Missing inputs must fail."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from tools import evaluate_detection as det
from tools import evaluate_occupancy as occ
from tools.forecasting.flow_gt import resolve_repo_path

ROOT = Path(__file__).resolve().parents[2]
OCC = ROOT / 'work_dirs/benchmark_mini_val'
DET = ROOT / 'work_dirs/benchmark_detection_mini_val'


def read(path):
    return json.loads(path.read_bytes())


@pytest.fixture(scope='module')
def frames():
    records = read(OCC / 'manifest.json')['frames']
    assert len(records) == len({f['sample_token'] for f in records}) == 81
    return records


@pytest.fixture(scope='module')
def progress():
    return read(OCC / 'progress.json')['frames']


@pytest.fixture(scope='module')
def replayed():
    # Keep only 17x17 matrices between tests, never 79 dense volumes.
    return {}


def replay_frame(frame, progress, replayed):
    token = frame['sample_token']
    if token in replayed:
        return replayed[token]
    row = progress[token]
    assert row['status'] == 'success'
    metadata, report, pred, hashes = occ.load_prediction(resolve_repo_path(row['prediction_dir']))
    assert token == metadata['sample_token'] == report['sample_token']
    assert metadata['reference_timestamp_us'] == frame['reference_timestamp_us']
    evaluation = resolve_repo_path(row['evaluation_dir'])
    commit = read(evaluation / 'evaluation_commit.json')
    assert token == commit['sample_token']
    assert hashes == commit['artifact_hashes']
    assert hashes['occupancy.npz']['sha256'] == row['prediction_sha256']
    gt_path = resolve_repo_path(frame['gt_path'])
    assert gt_path.name == Path(frame['lidar_filename']).name + '.npy'
    assert hashlib.sha256(gt_path.read_bytes()).hexdigest() == row['gt']['sha256'] == commit['gt']['sha256']
    gt, _ = occ.sparse_to_dense(np.load(gt_path, allow_pickle=False))
    matrix = occ.confusion_statistics(pred, gt)
    saved = (evaluation / 'evaluation.json').read_bytes()
    assert hashlib.sha256(saved).hexdigest() == row['evaluation_sha256']
    assert occ.summarize(matrix) == json.loads(saved)['metrics']
    replayed[token] = matrix
    return matrix


@pytest.mark.parametrize('index', range(81))
def test_occupancy_frame(index, frames, progress, replayed):
    frame = frames[index]
    if frame['frame_index'] == 0:
        row = progress[frame['sample_token']]
        assert row['status'] == 'failed'
        assert row['error']['stage'] == 'input_validation'
        assert 'No radar sweep at or before' in row['error']['message']
    else:
        replay_frame(frame, progress, replayed)


def test_recompute_pooled_occupancy(frames, progress, replayed):
    pooled = read(OCC / 'metrics_pooled.json')
    valid = [f for f in frames if f['frame_index'] != 0]
    assert pooled['status'] == 'partial'
    assert len(valid) == pooled['successful_frame_count'] == 79
    assert [f['sample_token'] for f in valid] == pooled['sample_tokens']
    matrices = [replay_frame(f, progress, replayed) for f in valid]
    metrics = occ.summarize(np.sum(matrices, axis=0))
    assert metrics == pooled['metrics']
    print(f"mini_val 79/81 IoU={metrics['occupancy_iou']:.6f} mIoU={metrics['semantic_miou']:.6f}")


@pytest.fixture(scope='module')
def detections(frames):
    saved = read(DET / 'evaluation.json')
    predictions = DET / 'predictions_nuscenes.json'
    assert hashlib.sha256(predictions.read_bytes()).hexdigest() == saved['identity']['prediction']['sha256']
    boxes = read(predictions)['results']
    rows = read(DET / 'progress.json')['frames']
    tokens = {f['sample_token'] for f in frames}
    assert tokens == set(rows) == set(boxes) == set(saved['sample_tokens'])
    assert saved['status'] == 'complete' and saved['coverage']['complete']
    assert not saved['support']['display_score_filter_applied']
    return boxes, rows, saved['metrics']


@pytest.mark.parametrize('index', range(81))
def test_detection_global_boxes(index, frames, detections):
    boxes, rows, _ = detections
    token = frames[index]['sample_token']
    directory = resolve_repo_path(DET / rows[token]['prediction_directory'])
    document = read(directory / 'detections.json')
    assert document['sample_token'] == token
    actual = det.global_boxes(document, read(directory / 'metadata.json'))
    assert len(actual) == len(boxes[token])
    for new, old in zip(actual, boxes[token]):
        for key in ('sample_token', 'detection_name', 'attribute_name', 'detection_score'):
            assert new[key] == old[key]
        for key in ('translation', 'velocity', 'rotation', 'size'):
            np.testing.assert_allclose(new[key], old[key], atol=1e-9, rtol=1e-9)


def test_recompute_official_detection(detections, tmp_path):
    from nuscenes import NuScenes
    from nuscenes.eval.detection.config import config_factory
    from nuscenes.eval.detection.evaluate import DetectionEval

    _, _, saved = detections
    nusc = NuScenes(version='v1.0-mini', dataroot=str(ROOT / 'data/nuscenes'), verbose=False)
    evaluator = DetectionEval(nusc, config_factory('detection_cvpr_2019'),
                              str(DET / 'predictions_nuscenes.json'), 'mini_val',
                              output_dir=str(tmp_path / 'official'), verbose=False)
    raw = det.finite_json(evaluator.main(plot_examples=0, render_curves=False))
    assert raw['mean_ap'] == pytest.approx(saved['mAP'], abs=1e-8)
    assert raw['nd_score'] == pytest.approx(saved['NDS'], abs=1e-8)
    assert len(raw['mean_dist_aps']) == 10
    assert raw['mean_dist_aps'] == pytest.approx(saved['per_class_ap'], abs=1e-8)
    assert raw['tp_errors'] == pytest.approx(saved['tp_errors'], abs=1e-8)
    for name in raw['mean_dist_aps']:
        assert raw['label_aps'][name] == pytest.approx(saved['per_class_ap_by_distance'][name], abs=1e-8)
        assert raw['label_tp_errors'][name] == pytest.approx(saved['per_class_tp_errors'][name], abs=1e-8)
    print(f"mini_val 81/81 mAP={raw['mean_ap']:.6f} NDS={raw['nd_score']:.6f}")
