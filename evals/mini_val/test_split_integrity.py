"""Check all ready histories and target identities before comparing mini_val scores."""
import json
from pathlib import Path

import pytest

from tools.forecasting.flow_gt import resolve_repo_path
from tools.forecasting.protocol import HISTORY_OFFSETS_US, HORIZONS_US, TOLERANCE_US, file_record

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / 'work/forecasting/training_readiness_after_cache_v1'
DATA = ROOT / 'data/nuscenes/v1.0-mini'


@pytest.fixture(scope='module')
def splits():
    result = {}
    for name, count in [('train', 147), ('validation', 26)]:
        manifest = json.loads((MANIFEST / f'{name}_manifest.json').read_bytes())
        windows = [w for w in manifest['windows'] if w['status'] == 'ready']
        assert len(windows) == manifest['ready_windows'] == count
        assert {w['scene'] for w in windows} <= set(manifest['official_scenes'])
        result[manifest['split']] = windows
    tokens = [{frame['sample_token'] for w in rows for frame in w['history'] + w['future']}
              for rows in result.values()]
    assert tokens[0].isdisjoint(tokens[1])
    return result


@pytest.fixture(scope='module')
def timestamps():
    poses = {p['token']: p['timestamp'] for p in json.loads((DATA/'ego_pose.json').read_bytes())}
    return {s['token']: (s['timestamp'], poses[s['ego_pose_token']])
            for s in json.loads((DATA/'sample_data.json').read_bytes())}


@pytest.fixture(scope='module')
def checked_files():
    # Adjacent windows share input and target files. Hash each one only once.
    return {}


@pytest.mark.parametrize('split,index', [('mini_train', i) for i in range(147)] +
                                          [('mini_val', i) for i in range(26)])
def test_history_cutoff_and_gt_pairing(split, index, splits, timestamps, checked_files):
    window = splits[split][index]
    cutoff = window['input_cutoff_us']
    records = window['history'] + window['future']
    assert len({f['sample_token'] for f in records}) == 6
    for frame, offset in zip(records, HISTORY_OFFSETS_US + HORIZONS_US):
        assert abs(frame['reference_timestamp_us'] - cutoff - offset) <= TOLERANCE_US
        assert frame['scene'] == window['scene']
        if offset > 0:
            gt = frame['target_gt']
            assert gt['split'] == split and gt['sample_token'] == frame['sample_token']
            assert gt['timestamp_us'] == frame['reference_timestamp_us']
            path = resolve_repo_path(gt['gt_path'])
            assert path.name == Path(gt['lidar_filename']).name + '.npy'
            if path not in checked_files:
                checked_files[path] = file_record(path)
            assert checked_files[path] == gt['file']
            continue
        cache = frame['history_input']['cache']
        assert cache['split'] == split and cache['strict_training_cache_usable']
        folder = resolve_repo_path(cache['folder'])
        for name in ('occupancy.npz', 'metadata.json', 'report.json', 'bev.png', 'resolved_config.py'):
            path = folder / name
            if path not in checked_files:
                checked_files[path] = file_record(path)
            assert checked_files[path] == cache['artifact_hashes'][name]
        metadata = json.loads((folder/'metadata.json').read_bytes())
        assert frame['sample_token'] == cache['sample_token'] == metadata['sample_token']
        assert frame['reference_timestamp_us'] == metadata['reference_timestamp_us']
        sensors = metadata['sensors']
        used = [sensors['keyframes'][k] for k in (*sensors['camera_order'], 'LIDAR_TOP')]
        used.extend(sensors['lidar_past_sweeps'])
        for channel in sensors['radar_order']:
            assert sensors['radar_sweeps'][channel]
            used.extend(sensors['radar_sweeps'][channel])
        times = []
        for sensor in used:
            sensor_time, pose_time = timestamps[sensor['sample_data_token']]
            assert sensor_time == sensor['timestamp_us']
            times.append(max(sensor_time, pose_time))
        assert max(times) == cache['latest_used_timestamp_us'] <= cutoff
