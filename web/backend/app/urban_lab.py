"""Content-addressed local lab reports, sharing the viewer's review history."""
import hashlib
import json
import os
import re
import time
from pathlib import Path

from fastapi import HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
from typing import Literal

from .benchmarks import CollectionSnapshot
from .collections import CollectionReviews
from .store import contained, InvalidArtifact


class ReviewAction(BaseModel):
    model_config = ConfigDict(extra='forbid',str_strip_whitespace=True)
    action: Literal['register','note','revise','submit','approved','rejected','needs_changes']
    comment: str = Field(min_length=1,max_length=4000)
    revision_id: int | None = Field(default=None,gt=0)
    fingerprint: str = Field(pattern=r'^[0-9a-f]{64}$')


class UrbanStore:
    def __init__(self,root):
        self.root = Path(root)

    def current(self):
        path = contained(self.root/'current',self.root)
        if not path.is_file():
            raise HTTPException(404,'Chưa có bản Urban Lab. Chạy công cụ tạo báo cáo tại máy.')
        digest = path.read_text(encoding='ascii').strip()
        if not re.fullmatch('[0-9a-f]{64}',digest):
            raise InvalidArtifact('Invalid Urban Lab pointer')
        return 'urban-'+digest

    def folder(self,identifier):
        if not re.fullmatch('urban-[0-9a-f]{64}',identifier):
            raise InvalidArtifact('Invalid Urban Lab ID')
        return self.root

    def snapshot(self,identifier):
        root = self.folder(identifier)
        digest = identifier[6:]
        path = contained(root/(digest+'.json'),root)
        if not path.is_file() or path.stat().st_size > 32*1024**2:
            raise InvalidArtifact('Missing or oversized Urban Lab bundle')
        content = path.read_bytes()
        if hashlib.sha256(content).hexdigest() != digest:
            raise InvalidArtifact('Urban Lab hash mismatch')
        payload = json.loads(content)
        if (not isinstance(payload,dict) or payload.get('schema')!='urban_review_v2'
                or payload.get('analysis_only_no_vehicle_control') is not True
                or payload.get('downstream_allowed') is not False):
            raise InvalidArtifact('Expected an analysis-only Urban Lab report')
        windows = payload.get('windows')
        if not isinstance(windows,list) or not windows:
            raise InvalidArtifact('Empty Urban Lab report')
        tokens = set()
        for w in windows:
            if (not isinstance(w,dict) or not re.fullmatch('[0-9a-f]{32}',str(w.get('token')))
                    or not re.fullmatch('[0-9a-f]{64}',str(w.get('artifact_sha256')))
                    or w['token'] in tokens or not isinstance(w.get('maps'),list) or len(w['maps'])!=4):
                raise InvalidArtifact('Invalid lab window')
            tokens.add(w['token'])
        manifest = dict(kind='urban_review_snapshot',schema_version=2,fingerprint_sha256=digest,
                        downstream_allowed=False,window_count=len(tokens),bytes=len(content))
        return CollectionSnapshot(detail=dict(benchmark_id=identifier,report=payload),manifest=manifest,
                                  paths={'report.json':path})


def register_routes(app,db,settings):
    store = UrbanStore(settings.urban_lab_root)
    reviews = CollectionReviews(db,settings,store)
    replay_root = Path(os.getenv('URBAN_REPLAY_DIR') or settings.state_directory)

    @app.post('/api/urban-lab/live')
    def request_replay(request: Request):
        if request.state.auth['role'] != 'engineer':
            raise HTTPException(403,'Engineer only')
        (replay_root/'live.request').touch()
        return dict(requested=True)

    @app.get('/api/urban-lab/live/clock')
    def live_clock(request: Request):
        if request.state.auth['role'] != 'engineer':
            raise HTTPException(403,'Engineer only')
        # Worker and API share the same system monotonic clock in WSL.
        return dict(monotonic_ms=time.perf_counter()*1000)

    @app.get('/api/urban-lab/live/stream')
    def stream(request: Request, after: int = 0):
        if request.state.auth['role'] != 'engineer':
            raise HTTPException(403,'Engineer only')

        def packets():
            # Bound connection lifetime so role and session are rechecked periodically.
            deadline = time.monotonic()+4
            cursor = after
            primed = False
            while time.monotonic() < deadline:
                item = live(request,cursor)
                if item['active']:
                    cursor = item['published_ms']
                    yield json.dumps(item).encode()+b'\n'
                elif not item.get('waiting'):
                    break
                elif not primed and not cursor:
                    # Flush the proxy and browser reader during GPU warm-up.
                    # The NDJSON client ignores empty lines. No frame or tick
                    # is emitted until the worker publishes actual predictions.
                    yield b'\n'
                    primed = True

        return StreamingResponse(packets(),media_type='application/x-ndjson',
                                 headers={'Cache-Control':'no-store, no-transform','X-Accel-Buffering':'no',
                                          'Content-Encoding':'identity'})

    @app.get('/api/urban-lab/live')
    def live(request: Request, after: int = 0):
        if request.state.auth['role'] != 'engineer':
            raise HTTPException(403,'Engineer only')
        path = replay_root / 'live.json'
        # A single outstanding request per viewer, bounded even if the producer stops.
        deadline = time.monotonic()+.25
        previous = None
        try:
            while True:
                try:
                    stat = path.stat()
                except FileNotFoundError:
                    # Wait for the initial publication during GPU warm-up instead of
                    # returning an idle response that defers the next poll by 400 ms.
                    if after or not (replay_root/'live.request').exists():
                        raise
                    if time.monotonic() >= deadline:
                        return dict(active=False,waiting=True)
                    time.sleep(.005)
                    continue
                revision = (stat.st_ino,stat.st_mtime_ns)
                if revision != previous:
                    with path.open('rb') as source:
                        payload = json.loads(source.read(512_000))
                    previous = revision
                # WSL can step wall time backwards during a replay. Use the
                # shared monotonic clock for freshness and file order for history.
                timed = 'published_monotonic_ms' in payload
                now = time.perf_counter()*1000 if timed else int(time.time()*1000)
                clock = 'published_monotonic_ms' if timed else 'published_ms'
                age = now - payload[clock]
                if not 0 <= age <= 1500:
                    break
                if payload['published_ms'] != after:
                    candidates = payload.pop('history',[])
                    if after:
                        if timed:
                            cursor = next((i for i in range(len(candidates)-1,-1,-1)
                                           if candidates[i]['published_ms']==after),None)
                            candidates = candidates[cursor+1:] if cursor is not None else []
                        for frame in candidates:
                            age_ms = now-frame[clock]
                            if (timed or after < frame['published_ms']) and 0 <= age_ms <= 350:
                                return dict(active=True,age_ms=age_ms,**frame)
                    return dict(active=True,age_ms=age,**payload)
                if time.monotonic() >= deadline:
                    return dict(active=False,waiting=True)
                time.sleep(.002)
        except (FileNotFoundError,ValueError,KeyError,TypeError):
            pass
        return dict(active=False)

    def describe(result):
        # Approval records a research review only. There is no export endpoint.
        result['permissions']['export'] = False
        return result

    @app.get('/api/urban-lab')
    def urban_lab(request: Request, fingerprint: str | None=None):
        identifier = store.current() if fingerprint is None else 'urban-'+fingerprint
        store.folder(identifier)
        user = request.state.auth
        reviews.require_view(user,identifier)
        snapshot = store.snapshot(identifier)
        return dict(**snapshot.detail,fingerprint=snapshot.fingerprint,
                    review=describe(reviews.describe(user,identifier,snapshot)))

    @app.post('/api/urban-lab/review')
    def review_lab(body: ReviewAction,request: Request):
        user = request.state.auth
        identifier = 'urban-'+body.fingerprint
        if body.action=='register':
            if identifier!=store.current():
                raise HTTPException(409,'Lab version changed. Reload before registering.')
            result = reviews.register(user,identifier,body.comment)
        elif body.action=='note':
            result = reviews.note(user,identifier,body.comment)
        else:
            if not body.revision_id:
                raise HTTPException(422,'Missing revision ID')
            if body.action=='revise':
                result = reviews.register(user,identifier,body.comment,True,body.revision_id,body.fingerprint)
            else:
                target = 'submitted' if body.action=='submit' else body.action
                result = reviews.transition(user,identifier,target,body.comment,body.revision_id,body.fingerprint)
        return describe(result)
