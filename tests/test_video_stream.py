"""Offline reconstruction, noncausal smoothing and online memory/cache contracts."""
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from tools.online_stream.fast_occfusion_runtime import OnlineStreamingStateBank, install_cached_csr_view_transform
from tools.video_offline import reconstruct_video_4d as video


@pytest.mark.parametrize('n', [0, 1, 2, 17])
def test_rts_stationary(n):
    xy = np.tile([3., -4.], (n, 1))
    positions, velocities = video.rts_kalman_smooth_2d(xy)
    np.testing.assert_array_equal(positions, xy)
    np.testing.assert_array_equal(velocities, np.zeros_like(xy))


@pytest.mark.parametrize('dt', [.1, .5, 1.])
def test_rts_reduces_noise_and_preserves_direction(dt):
    t = np.arange(32)[:, None] * dt
    clean = t * [2., -1.]
    noisy = clean + np.random.default_rng(5).normal(0, .3, clean.shape)
    pos, vel = video.rts_kalman_smooth_2d(noisy, dt)
    assert np.linalg.norm(pos-clean) < np.linalg.norm(noisy-clean)
    np.testing.assert_allclose(vel[5:].mean(axis=0), [2., -1.], atol=.2)
    assert not np.allclose(pos[0], noisy[0])


@pytest.mark.parametrize('n', [0, 1])
def test_no_single_frame_reconstruction(n):
    with pytest.raises(ValueError, match='at least 2'):
        video.reconstruct_sequence_4d([np.zeros((4, 4, 3))]*n)


@pytest.mark.parametrize('motion', [False, True])
def test_offline_decomposition(motion):
    a = np.zeros((90, 160, 3), 'B')
    b = a.copy()
    if motion:
        b[42:66, 44:124] = 210
    result = video.reconstruct_sequence_4d([a, b, a])
    labels, prob = result['occupancy_labels'], result['max_softmax_probability']
    assert labels.shape == prob.shape == (200, 200, 16)
    assert ((prob >= .5) & (prob <= 1)).all()
    assert result['road_voxels'] > 0 and result['static_voxels'] > 0
    if motion:
        assert [g['frame_index'] for g in result['gaussians_3d']] == [0, 1, 2]
        assert (labels == result['gaussians_3d'][-1]['class_id']).sum() == 45
    else:
        assert result['gaussians_3d'] == []
        assert set(np.unique(labels)) == {0, 11, 15}


def test_frame_directory_cli_uses_stride_and_marks_pseudo_data(tmp_path, monkeypatch):
    image = pytest.importorskip('PIL.Image')
    for i in (4, 1, 0, 2, 3):
        image.new('RGB', (40, 20), (i*20, 10, 100)).save(tmp_path / f'{i}.png')
    out = tmp_path / 'output'
    monkeypatch.setattr(video, 'resolve_repo_path', lambda path: video.Path(path))
    args = SimpleNamespace(video=None, frames_dir=tmp_path, max_frames=2, frame_stride=2)
    frames, _ = video._load_frames(args)
    assert [f[0, 0, 0] for f in frames] == [0, 40]
    monkeypatch.setattr(sys, 'argv', ['reconstruct', '--frames-dir', str(tmp_path),
                                     '--max-frames', '2', '--frame-stride', '2', '--out-dir', str(out)])
    assert video.main() == 0
    report = json.loads((out / 'reconstruction_report.json').read_bytes())
    assert report['frames_processed'] == 2
    assert report['source_kind'] == 'offline_video_decomposed_pseudo_4d'
    assert report['analysis_only_no_vehicle_control'] is True
    with np.load(out / 'occupancy.npz', allow_pickle=False) as npz:
        np.testing.assert_array_equal(npz['labels'], video.reconstruct_sequence_4d(frames)['occupancy_labels'])


@pytest.mark.parametrize('decay', [0, .25, .65, 1])
def test_bev_memory_track_update_and_unknown(decay):
    bank = OnlineStreamingStateBank((6, 4), decay)
    labels = np.zeros((6, 4, 3), 'B')
    labels[0, 0] = 255
    labels[2, 1] = 4
    prob = np.full(labels.shape, .9)
    initial = bank.step(labels, prob)
    assert initial['active_dynamic_bev_cells'] == 1
    assert initial['tracked_objects'] == 1
    assert bank.occ_prob_bev.sum() == 1
    labels[2, 1] = 0
    labels[4, 1] = 4
    bank.step(labels, prob, dt_s=.25)
    assert bank.occ_prob_bev[2, 1] == pytest.approx(decay)
    assert bank.occ_prob_bev[4, 1] == pytest.approx(1-decay)
    track, = bank.tracklets
    assert (track.track_id, track.age) == (1, 2)
    np.testing.assert_allclose(track.vxy, [1.6, 0])


def test_csr_key_change_and_independent_module_caches():
    class SingleScaleInverseMatrixVT:
        def get_vt_matrix(self, feats, meta):
            return (object(),)

    a, b = SingleScaleInverseMatrixVT(), SingleScaleInverseMatrixVT()
    model = SimpleNamespace(modules=lambda: [a, b, object()])
    stats = install_cached_csr_view_transform(model)
    assert install_cached_csr_view_transform(model)['patched_modules'] == 0
    features = np.zeros((1, 6, 4, 3, 2))
    meta = [dict(cam2img=np.eye(3))]
    first = a.get_vt_matrix(features, meta)
    assert a.get_vt_matrix(features.copy(), [SimpleNamespace(cam2img=np.eye(3))]) is first
    assert b.get_vt_matrix(features, meta) is not first
    assert a.get_vt_matrix(features[..., :1], meta) is not first
    meta[0]['cam2img'][0, 0] += .2
    assert a.get_vt_matrix(features, meta) is not first
    assert stats == dict(patched_modules=2, hits=1, misses=4)
