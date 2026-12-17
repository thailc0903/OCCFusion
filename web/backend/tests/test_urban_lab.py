"""Authenticated local snapshots and SQLite decisions in an isolated workspace."""
import hashlib
import json
import time
import pytest
from fastapi.testclient import TestClient

from web.backend.app.config import Settings
from web.backend.app.main import create_app
from web.backend.tests.auth_support import ensure_user, login

URI = '/api/urban-lab'


def publish(root, **changes):
    data = dict(schema='urban_review_v2', analysis_only_no_vehicle_control=True, downstream_allowed=False,
                windows=[dict(token='a'*32,artifact_sha256='f'*64,maps=[{}]*4)])
    data.update(changes)
    raw = json.dumps(data).encode()
    key = hashlib.sha256(raw).hexdigest()
    (root/(key+'.json')).write_bytes(raw)
    (root/'current').write_text(key)
    return key


@pytest.fixture
def lab(tmp_path):
    settings = Settings(tmp_path,(tmp_path,),state_root=tmp_path/'state',urban_lab_root=tmp_path)
    app = create_app(settings)
    ensure_user(app)
    ensure_user(app,'qa_reviewer','reviewer')
    with TestClient(app) as engineer,TestClient(app) as reviewer:
        assert engineer.get(URI).status_code==401
        login(engineer)
        login(reviewer,'qa_reviewer')
        yield engineer,reviewer,tmp_path,settings


@pytest.mark.parametrize('changes',[dict(downstream_allowed=True),dict(analysis_only_no_vehicle_control=False),
                                    dict(schema='v1'),dict(windows=[]),dict(windows=[{}])])
def test_invalid_bundle(lab,changes):
    client,_,root,_=lab
    publish(root,**changes)
    assert client.get(URI).status_code==422


def test_warmup_opens_stream_without_synthetic_frame(lab):
    engineer, _, _, _ = lab
    assert engineer.post(URI+'/live').status_code==200
    assert engineer.get(URI+'/live/stream').content==b'\n'


def test_rollback_does_not_repeat_history(lab):
    engineer, _, _, settings = lab
    path = settings.state_directory/'live.json'
    wall = int(time.time()*1000)
    tick = time.perf_counter()*1000
    frames = [dict(sequence=i,published_ms=wall+1800-i*800,
                   published_monotonic_ms=tick-200+i*100) for i in range(3)]
    path.write_text(json.dumps(dict(frames[2],history=frames[:2])))
    for i in (0,1):
        row = engineer.get(URI+'/live?after='+str(frames[i]['published_ms'])).json()
        assert row['sequence']==i+1 and 0<=row['age_ms']<350
    path.write_text(json.dumps(dict(frames[2],published_monotonic_ms=tick-2000)))
    assert not engineer.get(URI+'/live').json()['active']


def test_live_access_and_expiry(lab):
    engineer, reviewer, _, settings = lab
    endpoint = URI+'/live'
    assert reviewer.get(endpoint).status_code == 403
    assert reviewer.get(endpoint+'/stream').status_code == 403
    assert reviewer.get(endpoint+'/clock').status_code == 403
    start = time.perf_counter()*1000
    stamp = engineer.get(endpoint+'/clock').json()['monotonic_ms']
    assert start <= stamp <= time.perf_counter()*1000
    assert engineer.get(endpoint+'/stream').content == b''
    assert reviewer.post(endpoint).status_code == 403
    assert not (settings.state_directory/'live.request').exists()
    assert engineer.post(endpoint).status_code == 200
    assert (settings.state_directory/'live.request').is_file()
    assert engineer.get(endpoint).json() == dict(active=False,waiting=True)
    path = settings.state_directory/'live.json'
    for payload in ['{', '{"published_ms":0}', '{}']:
        path.write_text(payload)
        assert engineer.get(endpoint).json() == {'active':False}
    stamp = int(time.time()*1000)
    path.write_text(json.dumps(dict(published_ms=stamp,frame=17)))
    assert engineer.get(endpoint).json()['frame'] == 17
    assert engineer.get(endpoint+'?after='+str(stamp)).json() == dict(active=False,waiting=True)
    assert engineer.get(endpoint+'?after=1').json()['frame']==17
    stream = engineer.get(endpoint+'/stream')
    assert stream.headers['content-encoding']=='identity'
    assert [json.loads(v)['frame'] for v in stream.iter_lines()] == [17]
    stamp = int(time.time()*1000)
    path.write_text(json.dumps(dict(published_ms=stamp,frame=20,history=[
        dict(published_ms=stamp-200,frame=18),dict(published_ms=stamp-100,frame=19)])))
    assert engineer.get(endpoint).json()['frame']==20
    reply=engineer.get(endpoint+'?after='+str(stamp-200)).json()
    assert reply['frame']==19 and 'history' not in reply


def test_approval_and_new_snapshot(lab):
    e,r,root,settings=lab
    assert e.get(URI).status_code==404
    key=publish(root)
    body=dict(fingerprint=key,comment='Window evidence',action='register')
    url=URI+'/review'
    assert r.get(URI).status_code==403
    assert r.post(url,json=body).status_code==403
    draft=e.post(url,json=body).json()
    assert draft['state']=='draft' and not draft['permissions']['export']
    assert r.get(URI).status_code==403
    body.update(revision_id=draft['revision_id'],action='submit')
    assert e.post(url,json=body).json()['state']=='submitted'
    assert r.get(URI).json()['review']['permissions']['decide']
    body.update(action='approved')
    assert e.post(url,json=body).status_code==403
    assert r.post(url,json=dict(body,revision_id=100000)).status_code==409
    approved=r.post(url,json=body).json()
    assert approved['approval_valid'] and not approved['permissions']['export']
    assert r.post(url,json=body).status_code==409
    with TestClient(create_app(settings)) as other:
        login(other)
        assert other.get(URI).json()['review']['events']==approved['events']
    publish(root,run='new')
    assert r.get(URI).status_code==403
    assert e.get(URI).json()['review']['state']=='unregistered'
    assert r.get(URI,params={'fingerprint':key}).json()['review']['approval_valid']
    (root/(key+'.json')).write_text('{}')
    assert e.get(URI,params={'fingerprint':key}).status_code==422


def test_revision_and_notes(lab):
    e,r,root,_=lab
    url=URI+'/review'
    key=publish(root)
    def act(client,action,revision_id=None):
        body=dict(fingerprint=key,comment='Check alignment',action=action,revision_id=revision_id)
        res=client.post(url,json=body)
        assert res.status_code==200,res.text
        return res.json()
    rev=act(e,'register')['revision_id']
    act(e,'submit',rev)
    act(r,'note')
    act(r,'needs_changes',rev)
    second=act(e,'revise',rev)
    assert second['revision_number']==2
    assert r.get(URI).status_code==403
    act(e,'submit',second['revision_id'])
    assert act(r,'rejected',second['revision_id'])['state']=='rejected'
