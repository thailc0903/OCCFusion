"""Isolated drone snapshots with no access to the developer's live stream."""
import json
import os

import pytest
from fastapi.testclient import TestClient

from web.backend.app.config import Settings
from web.backend.app.main import create_app
from web.backend.tests.auth_support import ensure_user, login


def test_stream_backlog(tmp_path):
    from web.backend.app.drone import backlog
    frames = []
    for i in range(10):
        frame = dict(schema='drone_v3',analysis_only_no_vehicle_control=True,downstream_allowed=False,
                     stream_id='one',publish_index=i,sequence=5*i)
        frames.append(frame)
        path = tmp_path/f'recent-{i%8}.json'
        path.write_text(json.dumps(frame))
        os.utime(path,(100+i,100+i))
    for prev in (None,frames[6]):
        entries = list(backlog(tmp_path,106000000000,prev,frame))
        assert [p['sequence'] for _,p in entries]==[35,40]
    assert not list(backlog(tmp_path,0,None,frame))
    assert not list(backlog(tmp_path,106000000000,frames[6],dict(frame,stream_id='two')))
    assert not list(backlog(tmp_path,100000000000,None,frame))


def test_ipc_corrupt_fallback(tmp_path,monkeypatch):
    import struct,zlib
    from web.backend.app.drone import read_packet
    monkeypatch.setenv('DRONE_V4_IPC','1')
    raw = json.dumps(dict(schema='drone_v3',analysis_only_no_vehicle_control=True,
                          downstream_allowed=False,sequence=33)).encode()
    path = tmp_path/'live.json'
    path.write_bytes(raw)
    with (tmp_path/'live-v4.ring').open('wb') as f:
        f.truncate(8*2004096)
        f.write(struct.pack('<QII',path.stat().st_mtime_ns,len(raw),zlib.crc32(raw)))
        f.write(raw)
    assert read_packet(path,wire=True)[2]==raw
    with (tmp_path/'live-v4.ring').open('r+b') as f:
        f.seek(16)
        f.write(b'X')
    assert read_packet(path,wire=True)[2]==raw


@pytest.mark.parametrize('indent',[None,2])
def test_wire_packet(tmp_path,indent):
    from web.backend.app.drone import read_packet,encoded_packet
    payload = dict(schema='drone_v3',analysis_only_no_vehicle_control=True,downstream_allowed=False,
                   sequence=123,planes=['AQAB','AAAC'])
    path = tmp_path/'live.json'
    path.write_text(json.dumps(payload,indent=indent))
    stamp,frame,raw = read_packet(path,wire=True)
    line = encoded_packet(stamp,frame,raw)
    assert line.count(b'\n')==1 and json.loads(line)['frame']==payload
    assert json.loads(line)['cursor']==str(stamp)


@pytest.fixture
def station(tmp_path, monkeypatch):
    monkeypatch.setenv('DRONE_V3_ROOT', str(tmp_path))
    settings = Settings(tmp_path, (tmp_path,), state_root=tmp_path / 'state')
    app = create_app(settings)
    ensure_user(app)
    ensure_user(app, 'qa_reviewer', 'reviewer')
    with TestClient(app) as engineer, TestClient(app) as reviewer:
        assert engineer.get('/api/drone/live').status_code == 401
        assert engineer.get('/api/drone/live/stream').status_code == 401
        login(engineer)
        login(reviewer, 'qa_reviewer')
        yield engineer, reviewer, tmp_path, settings.state_directory


def test_immutable(station):
    engineer, reviewer, root, state = station
    assert reviewer.get('/api/drone/live/stream').status_code == 403
    assert engineer.get('/api/drone/live').json()['frame'] is None
    assert reviewer.post('/api/drone/freeze').status_code == 403
    frame = dict(schema='drone_v3', analysis_only_no_vehicle_control=True, downstream_allowed=False, sequence=1)
    (root / 'live.json').write_text(json.dumps(frame))
    snapshot = engineer.post('/api/drone/freeze').json()
    assert not snapshot['review']['permissions']['export']
    digest = snapshot['fingerprint']
    endpoint = '/api/drone/snapshot?fingerprint=' + digest
    (root / 'live.json').write_text(json.dumps(dict(frame, sequence=2)))
    assert engineer.get(endpoint).json()['frame'] == frame
    assert reviewer.get(endpoint).status_code in (403, 404)
    (state / 'drone-snapshots' / (digest + '.json')).write_bytes(b'{}')
    assert engineer.get(endpoint).status_code == 422


@pytest.mark.parametrize('bad', ['{}', '[]', 'broken', json.dumps(dict(
    schema='drone_v3', analysis_only_no_vehicle_control=True, downstream_allowed=True))])
def test_invalid(station, bad):
    engineer, _, root, _ = station
    (root / 'live.json').write_text(bad)
    assert engineer.get('/api/drone/live').status_code == 422
    assert engineer.post('/api/drone/freeze').status_code == 422
