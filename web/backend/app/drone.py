"""Authenticated read-only telemetry and immutable research review snapshots."""
import hashlib
import json
import os
from pathlib import Path
import re
import time
import sys
from contextlib import contextmanager
from fastapi.responses import StreamingResponse
from fastapi import HTTPException,Request

from .benchmarks import CollectionSnapshot
from .auth import SESSION_COOKIE
from .collections import CollectionReviews
from .config import REPO
from .store import contained,InvalidArtifact
from .urban_lab import ReviewAction


@contextmanager
def watch_frames(directory):
    """Wake on atomic frame publication on Linux. Retain polling for DrvFS."""
    fd = -1
    if sys.platform=='linux':
        import ctypes
        import select
        libc = ctypes.CDLL(None)
        if hasattr(libc,'inotify_init1') and hasattr(libc,'inotify_add_watch'):
            fd = libc.inotify_init1(os.O_NONBLOCK | os.O_CLOEXEC)
            # IN_MOVED_TO and IN_CLOSE_WRITE
            if fd>=0 and libc.inotify_add_watch(fd,os.fsencode(directory),0x88)<0:
                os.close(fd)
                fd = -1
        if fd>=0:
            poller = select.poll()
            poller.register(fd,select.POLLIN)
    # DrvFS can miss inotify events. Keep polling on mounted Windows paths.
    timeout_ms = 3 if str(directory).startswith('/mnt/') else 20
    def wait():
        if fd<0:
            time.sleep(.003)
        elif poller.poll(timeout_ms):
            os.read(fd,65536)
    try:
        yield wait
    finally:
        if fd>=0:
            os.close(fd)


def checked(raw):
    if len(raw)>2_000_000:
        raise InvalidArtifact('Oversized telemetry')
    try:
        payload = json.loads(raw)
    except ValueError as exc:
        raise InvalidArtifact('Invalid telemetry JSON') from exc
    if (not isinstance(payload,dict) or payload.get('schema')!='drone_v3' or payload.get('analysis_only_no_vehicle_control') is not True
            or payload.get('downstream_allowed') is not False):
        raise InvalidArtifact('Expected analysis-only drone evidence')
    return payload


def read_packet(path,*,wire=False):
    if wire and path.name=='live.json' and os.getenv('DRONE_V4_IPC')=='1':
        import mmap,struct,zlib
        try:
            stamp = path.stat().st_mtime_ns
            ring = path.with_name('live-v4.ring')
            with os.fdopen(os.open(ring,os.O_RDONLY|os.O_NOFOLLOW),'rb') as f:
                if os.fstat(f.fileno()).st_size==8*2004096:
                    with mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as pages:
                        for slot in range(8):
                            start = slot*2004096
                            tick,n,crc = struct.unpack_from('<QII',pages,start)
                            if tick==stamp and 0<n<=2000000:
                                raw = pages[start+16:start+16+n]
                                if zlib.crc32(raw)==crc:
                                    return stamp,checked(raw),raw
        except (OSError,ValueError):
            pass
    with path.open('rb') as f:
        size = os.fstat(f.fileno()).st_size
        if size>2_000_000:
            raise InvalidArtifact('Oversized telemetry')
        raw = f.read(size+1)
        stamp = os.fstat(f.fileno()).st_mtime_ns
    payload = checked(raw)
    return (stamp,payload,raw) if wire else (stamp,payload)


def backlog(root,cursor,previous,latest):
    """Only replay real packets from this producer, in publication order."""
    run = latest.get('stream_id')
    end = latest.get('publish_index')
    if not cursor or not run or type(end) is not int or end<1:
        return
    if previous and previous.get('stream_id')!=run:
        return
    start = previous.get('publish_index') if previous else None
    if type(start) is int and start+1==end:
        return
    packets = []
    for index in range(end-1,max(-1,end-8),-1):
        if index==start:
            break
        try:
            stamp,payload = read_packet(contained(root/f'recent-{index%8}.json',root))
        except FileNotFoundError:
            break
        if payload.get('stream_id')!=run or payload.get('publish_index')!=index:
            break
        if stamp==cursor:
            start = index
            break
        packets.append((stamp,payload))
    if type(start) is int and start<end:
        yield from reversed(packets)


def encoded_packet(stamp,payload,raw=None):
    if raw and raw.isascii() and b'\n' not in raw and b'\r' not in raw:
        # The producer already wrote a checked, single-line object.
        age = max(0,time.time()*1000-stamp/1e6)
        return b'{"frame":'+raw+f',"cursor":"{stamp}","age_ms":{age}}}\n'.encode()
    return json.dumps(dict(frame=payload,cursor=str(stamp),age_ms=max(0,time.time()*1000-stamp/1e6)),
                      separators=(',',':')).encode()+b'\n'


class DroneStore:
    def __init__(self,root):
        self.root = root

    def folder(self,identifier):
        if not re.fullmatch('drone-[a-f0-9]{64}',identifier):
            raise HTTPException(422,'Invalid snapshot ID')
        return self.root

    def snapshot(self,identifier):
        path = contained(self.folder(identifier)/(identifier[6:]+'.json'),self.root)
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=identifier[6:]:
            raise InvalidArtifact('Drone snapshot integrity failure')
        return CollectionSnapshot(detail=dict(benchmark_id=identifier,report=checked(raw)),
                                  manifest=dict(kind='drone_v3',schema_version=3,downstream_allowed=False,
                                                fingerprint_sha256=identifier[6:],bytes=len(raw)),
                                  paths={'report.json':path})


def register_routes(app,db,settings):
    root = Path(os.getenv('DRONE_V3_ROOT',REPO/'work/drone-v3'))
    store = DroneStore(settings.state_directory/'drone-snapshots')
    reviews = CollectionReviews(db,settings,store)

    def read():
        # A new seed can arrive before a complete frame after a long pause.
        live = contained(root/'live.json',root)
        seed = contained(root/'seed.json',root)
        fresh_seed = seed.is_file() and (not live.is_file() or seed.stat().st_mtime-live.stat().st_mtime>1.5)
        for name in (('seed.json','live.json') if fresh_seed else ('live.json','seed.json')):
            path = contained(root/name,root)
            if path.is_file():
                with path.open('rb') as handle:
                    return handle.read(2_000_001),os.fstat(handle.fileno()).st_mtime
        return None,None

    def describe(user,key):
        reviews.require_view(user,key)
        snap = store.snapshot(key)
        review = reviews.describe(user,key,snap)
        review['permissions']['export'] = False
        return dict(frame=snap.detail['report'],fingerprint=snap.fingerprint,review=review)

    @app.get('/api/drone/live')
    def live(request:Request):
        if request.state.auth['role']!='engineer':
            raise HTTPException(403,'Engineer only')
        raw,stamp = read()
        if not raw:
            return dict(frame=None)
        return dict(frame=checked(raw),age_ms=max(0,(time.time()-stamp)*1000))

    @app.get('/api/drone/live/stream')
    def stream(request:Request, after:int=0):
        if request.state.auth['role']!='engineer':
            raise HTTPException(403,'Engineer only')
        path = contained(root/'live.json',root)

        def frames():
            with watch_frames(path.parent) as wait:
                yield from packets(wait)

        def packets(wait):
            cursor = after
            previous = None
            deadline = time.monotonic()+5
            idle = time.monotonic()+6
            yield b'\n'
            while time.monotonic()<idle:
                if time.monotonic()>=deadline:
                    # Preserve the original access check without reconnecting
                    # through Next.js on a timer during a continuous stream.
                    user = request.app.state.identity.authenticate(request.cookies.get(SESSION_COOKIE))
                    if not user or user['role']!='engineer':
                        return
                    deadline = time.monotonic()+5
                try:
                    stamp = path.stat().st_mtime_ns
                    if stamp!=cursor:
                        stamp,payload,raw = read_packet(path,wire=True)
                        for pending in backlog(root,cursor,previous,payload):
                            yield encoded_packet(*pending)
                        cursor,previous = stamp,payload
                        idle = time.monotonic()+6
                        yield encoded_packet(cursor,payload,raw)
                except FileNotFoundError:
                    pass
                wait()
        return StreamingResponse(frames(),media_type='application/x-ndjson',
                                 headers={'Cache-Control':'no-store, no-transform','X-Accel-Buffering':'no',
                                          'Content-Encoding':'identity'})

    @app.post('/api/drone/freeze')
    def freeze(request:Request):
        user = request.state.auth
        if user['role']!='engineer':
            raise HTTPException(403,'Engineer only')
        raw,_ = read()
        if not raw:
            raise HTTPException(404,'No telemetry')
        frame = checked(raw)
        if 'oem_v4' in frame:
            raise HTTPException(422,'Reserved review field')
        if os.getenv('DRONE_V4_REVIEW')=='1':
            from .drone_review_v4 import evidence
            folder = REPO/'work/v4'
            claims = folder/'claims'/f"{hashlib.sha256(raw).hexdigest()}.json"
            if not (folder/'oem.json').is_file():
                raise HTTPException(409,'Generate work/v4/oem.json before review')
            frame['oem_v4'] = evidence(frame,(folder/'oem.json').read_bytes(),
                                        json.loads(claims.read_bytes()) if claims.is_file() else [])
            raw = json.dumps(frame,allow_nan=False,sort_keys=True,separators=(',',':')).encode()
            checked(raw)
        digest = hashlib.sha256(raw).hexdigest()
        store.root.mkdir(exist_ok=True,parents=True)
        path = contained(store.root/(digest+'.json'),store.root)
        if not path.exists():
            import tempfile
            with tempfile.NamedTemporaryFile(dir=store.root,delete=False) as f:
                f.write(raw)
            Path(f.name).replace(path)
        return describe(user,'drone-'+digest)

    @app.get('/api/drone/snapshot')
    def snapshot(request:Request,fingerprint:str):
        return describe(request.state.auth,'drone-'+fingerprint)

    @app.post('/api/drone/review')
    def review(request:Request,body:ReviewAction):
        user = request.state.auth
        key = 'drone-'+body.fingerprint
        reviews.require_view(user,key)
        store.snapshot(key)
        if body.action=='register':
            reviews.register(user,key,body.comment)
        elif body.action=='note':
            reviews.note(user,key,body.comment)
        elif not body.revision_id:
            raise HTTPException(422,'Missing revision ID')
        elif body.action=='revise':
            reviews.register(user,key,body.comment,True,body.revision_id,body.fingerprint)
        else:
            reviews.transition(user,key,'submitted' if body.action=='submit' else body.action,
                               body.comment,body.revision_id,body.fingerprint)
        return describe(user,key)
