import base64
import io
import shutil
import sys
import zlib
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image
from tools.drone_stream import engine, fec_v4, png_v42
from tools.drone_stream.fusion import compile_carve,SHAPE
from tools.drone_stream.telemetry import CausalTelemetryRingBuffer
from tools.drone_stream.socket_eval import monitored_send
from tools.urban_lab.risk_v4 import temporal_guard
from tools.report_v41 import transitions


@pytest.mark.skipif(not shutil.which('g++'),reason='C++ compiler unavailable')
def test_guard_merges_height_and_obstacle():
    native = compile_carve()
    rng = np.random.default_rng(42)
    for bound in (17,256):
        grid = rng.integers(0,bound,size=SHAPE,dtype=np.uint8)
        grid[0,:] = np.arange(200,dtype=np.uint8)[:,None]
        grid[1,:] = 0
        grid[1,0,:2] = [10,16]
        labels,obs = native.guard_map(grid)
        np.testing.assert_array_equal(labels,grid.max(-1))
        np.testing.assert_array_equal(obs,((grid>=1)&(grid<=10)).any(-1))


@pytest.mark.parametrize('palette,count',[(engine.GAIN,2),(engine.GEOMETRY,3),(engine.SEMANTIC,17)])
def test_png_pixels_and_orientation(monkeypatch,palette,count):
    indices = np.random.default_rng(42).integers(0,count,(200,200),dtype=np.uint8)
    monkeypatch.setattr(engine,'FAST_PNG',True)
    image = Image.open(io.BytesIO(base64.b64decode(engine.png(indices,palette))))
    np.testing.assert_array_equal(np.asarray(image),indices.T[::-1])
    assert bytes(image.getpalette())==palette[41:-4]


def test_threads_and_fallback(monkeypatch):
    inputs = [np.random.default_rng(i).integers(0,256,(200,201),dtype=np.uint8) for i in range(12)]
    with ThreadPoolExecutor(3) as pool:
        for src,encoded in zip(inputs,pool.map(png_v42.encode,inputs)):
            assert zlib.decompress(encoded)==src.tobytes()
    def unavailable():
        raise OSError()
    monkeypatch.setattr(png_v42,'Compressor',unavailable)
    with ThreadPoolExecutor(1) as pool:
        assert zlib.decompress(pool.submit(png_v42.encode,inputs[0]).result())==inputs[0].tobytes()


def test_exact_and_delayed_pose_in_one_scan():
    b = CausalTelemetryRingBuffer()
    for t,x in [(100000,0),(200000,2)]:
        b.push(dict(v=3,kind='pose',us=t,seq=t,xyz=[x,0,10],xyzw=[0,0,0,1],gyro=[0,0,0]))
    b.push(dict(v=3,kind='lidar',seq=1,us=200000,points=[[1,0,-10,.5,0]]))
    b.push(dict(v=3,kind='radar',seq=1,us=200000,points=[[1,0,-10,0,0,0,-50000]]))
    frame = b.anchor(200000)
    np.testing.assert_allclose(frame['lidar'][0,:3],[3,0,0])
    np.testing.assert_allclose(frame['radar'][0,:3],[2,0,0])


def test_guard_visibility():
    a = np.zeros((50,50),bool)
    b = a.copy()
    b[10:13,10:13] = True
    assert temporal_guard(a,b,(~a,a),a)==0
    assert temporal_guard(a,b,(~a,a),~a)==9
    assert temporal_guard(b,b,(~a,~a),~a)==0


def test_marker_loss_and_duplicate(monkeypatch):
    monkeypatch.setattr(fec_v4,'LANES',32)
    wire = []
    previous = None
    for seq in range(2):
        data,previous = fec_v4.encode(f'frame{seq}\n'.encode(),seq,previous)
        marker = b'END4'+seq.to_bytes(8,'big')+(100000*seq).to_bytes(8,'big')
        wire.extend(data)
        wire.extend([marker]*(seq+1))
    assert list(fec_v4.receive(wire))==[b'frame0',b'frame1']


def test_sender_stops_on_receiver_error():
    with pytest.raises(RuntimeError,match='Receiver stopped'):
        monitored_send([sys.executable,'-c','import time; time.sleep(5)'],SimpleNamespace(poll=lambda:1),1)


def test_same_events_required():
    row = dict(token='a',offset=0,horizon=1,priority_event='fp')
    assert transitions([row],[dict(row,priority_event='tn')])=={'fp->tn':1}
    with pytest.raises(ValueError):
        transitions([row],[dict(row,priority_event='fn')])
    with pytest.raises(ValueError):
        transitions([row],[dict(row,offset=1)])
