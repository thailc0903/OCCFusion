"""Validate the two-scene mini_val occupancy timing ledger across restarts."""
import csv
import hashlib
import json
import math
from itertools import groupby


def occupancy_forwards(folder, report):
    raw = (folder / 'manifest.json').read_bytes()
    assert hashlib.sha256(raw).hexdigest() == report['manifest_sha256']
    frames = json.loads(raw)['frames']
    assert len(frames) == len({f['sample_token'] for f in frames}) == 81
    assert {f['scene'] for f in frames if f['frame_index'] == 0} == {'scene-0103', 'scene-0916'}
    with (folder / 'timings.csv').open(newline='') as fh:
        groups = [(key, list(rows)) for key, rows in groupby(csv.DictReader(fh), lambda r: r['session_id'])]
    sessions = report['sessions']
    assert [key for key, _ in groups] == [s['id'] for s in sessions]
    assert len(set(s['id'] for s in sessions)) == len(sessions)
    assert len(groups[-1][1]) == 81 and report['session_id'] == groups[-1][0]
    assert len({s['benchmark_script_sha256'] for s in sessions}) == 1
    measured = {}
    for session, (_, rows) in zip(sessions, groups):
        assert len(rows) <= 81 and session['warmup_forwards_per_process'] == 1
        new = cached = failed = 0
        for frame, row in zip(frames, rows):
            token = frame['sample_token']
            assert (row['sample_token'], row['scene'], int(row['frame_index'])) == (
                token, frame['scene'], frame['frame_index'])
            source = row['prediction_source']
            assert source == row['evaluation_source']
            if frame['frame_index'] == 0:
                assert row['status'] == 'failed' and source == 'none'
                failed += 1
            elif token in measured:
                assert row['status'] == 'success' and source == 'cache'
                cached += 1
            else:
                assert row['status'] == 'success' and source == 'new'
                assert 0 < float(row['forward_s']) < math.inf
                assert row['warmup'] == str(new == 0)
                measured[token] = row
                new += 1
                continue
            assert not row['forward_s'] and row['warmup'] == 'False'
        assert new == session['predictions_new'] == session['evaluations_new'] == session['completed_forwards']
        assert cached == session['predictions_cached'] == session['evaluations_cached']
        assert failed == session['failed_frames']
    assert len(measured) == 79
    return list(measured.values())
