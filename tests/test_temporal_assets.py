"""Temporal CLI data boundaries using disposable caches and detection boxes."""
import hashlib
import json

import numpy as np
import pytest

from tools.forecasting.kinematic_priors import SavedDetectionVelocityIndex
from tools.run_phase2_safety_uq import anchor_frame_index
from tools.train_temporal_4d import VerifiedAssetLoader


def test_filtered_window_is_not_the_scene_frame():
    window = dict(anchor_token='sample', history=[dict(sample_token='sample', frame_index=18)])
    assert anchor_frame_index(window) == 18
    window['anchor_token'] = 'other'
    with pytest.raises(ValueError, match='anchor'):
        anchor_frame_index(window)


@pytest.mark.parametrize('change', ['none', 'occupancy.npz', 'metadata.json', 'token', 'missing'])
def test_cache_verification(tmp_path, change):
    loader = VerifiedAssetLoader(None, root=tmp_path)
    labels = np.array([[[0, 4]]], 'B')
    np.savez(tmp_path/'occupancy.npz', labels=labels, max_softmax_probability=np.array([[[.8, .9]]]))
    (tmp_path/'metadata.json').write_text(json.dumps({'sample_token': 'x'}))
    hashes = {p.name: dict(sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in tmp_path.iterdir()}
    cache = dict(folder='.', status='valid_v1_prediction_cache', artifact_hashes=hashes)
    entry = dict(sample_token='x', history_input=dict(cache=cache))
    if change == 'none':
        result, prob, metadata = loader.load_cached_frame(entry)
        np.testing.assert_array_equal(result, labels)
        np.testing.assert_allclose(prob, [[[.8, .9]]])
        assert metadata['sample_token'] == 'x'
        return
    if change == 'missing':
        entry['history_input']['cache'] = None
    elif change == 'token':
        entry['sample_token'] = 'y'
    else:
        (tmp_path/change).write_bytes(b'changed')
    with pytest.raises(ValueError, match='mismatch|Missing strict'):
        loader.load_cached_frame(entry)


@pytest.mark.parametrize('status,valid_hash', [('valid_gt', True), ('valid_gt', False), ('missing', True)])
def test_future_gt_rejects_changed_bytes(tmp_path, status, valid_hash):
    loader = VerifiedAssetLoader(None, root=tmp_path)
    path = tmp_path/'gt.npy'
    np.save(path, [[2, 1, 0, 7], [0, 0, 0, 0]])
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    target = dict(status=status, gt_path=path.name, file=dict(sha256=digest if valid_hash else 'bad'))
    entry = dict(sample_token='future', target_gt=target)
    if valid_hash and status == 'valid_gt':
        dense = loader.load_gt_dense(entry)
        assert dense[2, 1, 0] == 7 and dense[0, 0, 0] == 255 and dense[1, 1, 1] == 0
    else:
        with pytest.raises(ValueError, match='GT'):
            loader.load_gt_dense(entry)


@pytest.mark.parametrize('name,speed', [('car', 35), ('pedestrian', 6), ('bicycle', 15), ('barrier', 0)])
@pytest.mark.parametrize('yaw', [0, np.pi/2])
def test_box_score_priority_speed_cap_and_rotation(tmp_path, name, speed, yaw):
    box = dict(center=[.25, .25, 0], dimensions=[4, 1, 2], label=0, yaw=yaw)
    boxes = [dict(box, score=.99, velocity=[100, 0]), dict(box, score=.3, velocity=[0, 5])]
    doc = dict(class_names=[name], reference_timestamp_us=100, boxes=boxes)
    (tmp_path/'detections.json').write_text(json.dumps(doc))
    progress = dict(frames={'x': dict(status='complete', prediction_directory='.')})
    (tmp_path/'progress.json').write_text(json.dumps(progress))
    detector = SavedDetectionVelocityIndex(tmp_path)
    with pytest.raises(ValueError, match='Noncausal'):
        detector.extract_bev('x', 99)
    flow, conf = detector.extract_bev('x', 100)
    if not speed:
        assert not flow.any() and not conf.any()
        return
    x, y = (100, 103) if yaw else (103, 100)
    np.testing.assert_array_equal(flow[:, x, y], [speed, 0])
    assert conf[x, y] == pytest.approx(.98)
    assert conf[y, x] == 0
