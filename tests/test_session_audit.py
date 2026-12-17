import csv
import hashlib
import json

import pytest

from tools.urban_lab.session_audit import occupancy_forwards


@pytest.mark.parametrize('corruption', [
    None, 'token', 'warmup', 'cache_time', 'duplicate', 'missing', 'count', 'hash', 'orphan',
])
def test_resume_ledger(tmp_path, corruption):
    frames = [dict(sample_token=str(i), scene='scene-0103' if i < 41 else 'scene-0916',
                   frame_index=i if i < 41 else i - 41) for i in range(81)]
    raw = json.dumps(dict(frames=frames)).encode()
    (tmp_path / 'manifest.json').write_bytes(raw)
    report = dict(manifest_sha256=hashlib.sha256(raw).hexdigest(), session_id='b', sessions=[])
    rows = []
    for key, end, first, count, cached in [('a', 48, 1, 46, 0), ('b', 81, 48, 33, 46)]:
        report['sessions'].append(dict(
            id=key, predictions_new=count, evaluations_new=count, completed_forwards=count,
            predictions_cached=cached, evaluations_cached=cached, failed_frames=2,
            benchmark_script_sha256='same', warmup_forwards_per_process=1))
        for i, frame in enumerate(frames[:end]):
            failed = frame['frame_index'] == 0
            source = 'none' if failed else 'cache' if i < first else 'new'
            rows.append(dict(**frame, session_id=key, status='failed' if failed else 'success',
                             prediction_source=source, evaluation_source=source,
                             warmup=i == first, forward_s=1 if source == 'new' else ''))
    if corruption == 'token':
        rows[-1]['sample_token'] = '79'
    elif corruption == 'warmup':
        rows[96]['warmup'] = False
    elif corruption == 'cache_time':
        rows[49]['forward_s'] = 1
    elif corruption == 'duplicate':
        rows[49].update(prediction_source='new', evaluation_source='new', forward_s=1)
    elif corruption == 'missing':
        rows.pop()
    elif corruption == 'count':
        report['sessions'][1]['predictions_cached'] = 45
    elif corruption == 'hash':
        report['manifest_sha256'] = ''
    elif corruption == 'orphan':
        rows[1].update(prediction_source='cache', evaluation_source='cache', forward_s='')
    with (tmp_path / 'timings.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    if corruption:
        with pytest.raises(AssertionError):
            occupancy_forwards(tmp_path, report)
    else:
        assert len(occupancy_forwards(tmp_path, report)) == 79
