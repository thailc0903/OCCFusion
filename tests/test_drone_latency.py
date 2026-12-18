"""Equivalence guards for optimizations in the sensor-to-display path."""
import shutil
import base64
import cv2

import numpy as np
import pytest
import torch

from tools.drone_stream.fusion import SHAPE, air_ground, compile_carve
from tools.drone_stream.safety import Safety, masks
from tools.urban_lab.algorithms import column_evidence, evidence_score, conservative_alerts
from tools.urban_lab.stream_flow import dense_flow


def test_health_gray_bins(monkeypatch):
    from tools.drone_stream.fusion import health
    image = np.repeat(np.arange(256,dtype=np.uint8).reshape(16,16,1),3,axis=2)
    projection = [np.array([[.1,0,0,8],[0,.1,0,8],[0,0,0,1.]])]
    args = np.empty((0,4)),np.empty((0,6)),projection
    actual = health([image],*args)
    # Feed identical luminance through the original float floor division.
    monkeypatch.setattr(cv2,'cvtColor',lambda im,code: im[:,:,0].astype('f'))
    expected = health([image],*args)
    np.testing.assert_allclose(actual,expected,atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')
def test_warm_stream_stops(monkeypatch):
    from tools.drone_stream.__main__ import keep_warm
    from threading import Event
    stop = Event()
    calls = []
    def pulse(cycles):
        calls.append(cycles)
        stop.set()
    monkeypatch.setattr(torch.cuda,'_sleep',pulse)
    keep_warm(stop)
    assert len(calls)==1 and calls[0]>0


def test_independent_selection_is_bound_to_digest_and_scene():
    from tools.corruption.verify_independent import validate_selection
    from nuscenes.utils.splits import mini_val, val, mini_train
    scene = sorted(set(val)-set(mini_train)-set(mini_val))[0]
    selection = dict(split='trainval_nonmini',frames=[[scene,5,'a','a.npy']],sha256='digest')
    report = dict(split=selection['split'],evaluated_frames=[dict(scene=scene,frame_index=5,sample_token='a')])
    validate_selection(selection,report,'digest')
    with pytest.raises(ValueError):
        validate_selection(selection,report,'other')
    with pytest.raises(ValueError):
        validate_selection(dict(selection,frames=selection['frames']*2),report,'digest')
    selection['frames'][0][0] = report['evaluated_frames'][0]['scene'] = mini_val[0]
    with pytest.raises(ValueError):
        validate_selection(selection,report,'digest')


def test_socket_decode_matches_demo():
    from tools.drone_stream.__main__ import packet_groups
    from tools.drone_stream.telemetry import decode
    lines = ['{"kind":"car","v":3,"seq":2,"us":20,"points":[[1,0,1]]}',
             '{"kind":"tick","v":3,"us":20,"simulated":true}']
    stamp,packet,simulated = next(packet_groups(lines,parsed=True))
    assert stamp==20 and simulated
    np.testing.assert_array_equal(decode(packet[0])[-1],decode(lines[0])[-1])


def test_indexed_maps():
    from tools.drone_stream.engine import picture, png, SEMANTIC, GAIN
    def decode(encoded):
        return cv2.imdecode(np.frombuffer(base64.b64decode(encoded),np.uint8),1)
    rng = np.random.default_rng(20)
    classes = rng.integers(0,17,(200,200),dtype='uint8')
    np.testing.assert_array_equal(decode(png(classes,SEMANTIC)),
                                  cv2.applyColorMap(classes.T[::-1]*15,cv2.COLORMAP_TURBO))
    gain = (classes>10).astype('uint8')
    np.testing.assert_array_equal(decode(png(gain,GAIN)),gain.T[::-1,:,None]*[154,220,49])
    grid = np.zeros(SHAPE,'f')
    grid[20,30,5] = -1
    grid[21,30,5] = 1
    colors = decode(picture(grid))
    assert colors[169,20].tolist()==[87,65,39]
    assert colors[169,21].tolist()==[89,199,236]


@pytest.mark.skipif(not shutil.which('g++'), reason='native path requires g++')
def test_native_memory_decay_and_missing_car():
    kernel = compile_carve()
    rng = np.random.default_rng(37)
    memory = rng.standard_normal(SHAPE).astype('f')
    reference = memory.copy()
    for fresh in [True,False,True]:
        air = rng.choice([-.45,0,1.25], SHAPE).astype('f')
        car = rng.choice([-.45,0,1.25], SHAPE).astype('f')
        q = rng.uniform(-.1,1.1,size=SHAPE[:2]).astype('f')
        obs,gain,pct = air_ground(car,air,q)
        if not fresh:
            obs -= car
        reference = (reference*np.float32(.91)+obs).clip(-6,6)
        actual,coverage = kernel.integrate(memory,car,air,q,.91,fresh)
        np.testing.assert_array_equal(actual,gain)
        np.testing.assert_array_equal(memory,reference)
        assert coverage==pytest.approx(pct)


def test_column_and_sparse_evidence():
    rng = np.random.default_rng(71)
    labels = np.zeros((3,*SHAPE),'uint8')
    labels[:,:,:20] = rng.integers(0,17,size=(3,200,20,16),dtype='uint8')
    labels[:,0,0,3:5] = 7
    points = rng.normal(size=(100,3))
    aligned = np.zeros_like(labels)
    aligned[...,4:] = labels[...,:12]
    p = points.copy()
    p[:,2] -= 1.5
    support = evidence_score(aligned,p)
    occupied,vertical,vulnerable,_ = masks(labels)
    np.testing.assert_array_equal(column_evidence(occupied,vertical,vulnerable,p),support)
    fields = [(np.array([3,3,4],np.int32),np.array([[90,0],[0,1],[56,0]],'f')) for _ in range(3)]
    velocity = dense_flow(fields)
    boxes = [dict(detection_name='pedestrian',detection_score=.9,translation=[-50,-50,0],velocity=[0,1])]
    zero = np.zeros(SHAPE,'f')
    args = boxes,1,points,zero,zero,zero
    before,alerts,_ = Safety().check(labels,velocity,velocity,*args)
    after,actual,_ = Safety().check(labels,None,None,*args,sparse=fields)
    assert before==after and after['flags']['kinematics']==3
    np.testing.assert_array_equal(actual,alerts)
    np.testing.assert_array_equal(actual,conservative_alerts(aligned,support))


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')
@torch.inference_mode()
def test_gpu_single_pass_labels():
    from tools.urban_lab.fused_labels import single_max
    logits = torch.randn((1,200,200,16,17),device='cuda',dtype=torch.float16)
    logits[:,0] = 0
    torch.testing.assert_close(single_max(logits),logits.argmax(-1).byte())


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')
@torch.inference_mode()
def test_real_checkpoint_output():
    from tools.drone_stream.engine import DEFAULT,StreamNet3D
    if not DEFAULT.is_file():
        pytest.skip('No Student checkpoint')
    session = StreamNet3D(DEFAULT,'cuda',mirror=False)
    rng = np.random.default_rng(9)
    points = rng.uniform([-25,-25,0,0],[25,25,4,1],size=(900,4))
    radar = rng.normal(size=(50,6))
    T = np.diag([1.,-1.,-1.,1.])
    T[2,3] = 25.
    im = rng.integers(0,256,size=(180,320,3),dtype='uint8')
    camera = im,np.array([[115.,0,160],[0,115,90],[0,0,1]]),T
    actual = session.predict(points,radar,camera)
    session.lift = None
    ref = session.predict(points,radar,camera)
    for x,y in zip(actual[:3],ref[:3]):
        np.testing.assert_array_equal(x,y)
