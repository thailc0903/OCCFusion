"""Verify exact equality on real inputs before benchmarking fused GPU replay."""
import json
import os
from time import perf_counter
import sys
from pathlib import Path
import hashlib
import cv2
import numpy as np
import torch
from .stream_model import StreamNet,StreamSession,calibrate_head,frames,check_training
from .stream_features import DATA,read_packet,rasterize,sensors


def verify(folder):
    cv2.setNumThreads(1)
    ck = folder/'model.pt'
    run = json.loads((folder/'stream.json').read_bytes())
    assert hashlib.sha256(ck.read_bytes()).hexdigest()==run['sha256']
    state = torch.load(ck,map_location='cpu',weights_only=True)
    groups = frames()
    check_training(state,groups)
    model = StreamNet(state['spatial'],state.get('lidar_gate',False))
    model.load_state_dict(state['state'])
    calibrate_head(model,.6,.35)
    session = StreamSession(model,True,True,True)
    plain = StreamNet(state['spatial'],state.get('lidar_gate',False))
    plain.load_state_dict(state['state'])
    calibrate_head(plain,.6,.35)
    reference = StreamSession(plain,True,True)
    labels = np.load(folder/'stream-labels.npy')
    tables = sensors._load_nuscenes_sensor_tables(DATA)
    native = None
    if os.getenv('URBAN_NATIVE_HORIZON')=='1':
        from .last_horizon import compile_forecast
        from . import stream_flow as flow
        native = compile_forecast()
        timings = []
        assert run['radar_sigma']==flow.RADAR_SIGMA
    assert len(labels)==len(groups['validation'])==len(run['frames'])==81
    for i,row in enumerate(groups['validation']):
        token = row['token']
        assert token==run['frames'][i]['token']
        x = rasterize(tables,token,read_packet(tables,token,2))[0]
        np.testing.assert_array_equal(session.predict(session.stage(x)),labels[i])
        np.testing.assert_array_equal(reference.predict(x),labels[i])
        if native:
            speed = flow.radar_velocity(x,True,True)
            t0 = perf_counter()
            old = flow.rollout(labels[i],x,last_only=True,speed=speed)[0][-1]
            t1 = perf_counter()
            new = native(labels[i],x,speed)
            timings.append(((t1-t0)*1000,(perf_counter()-t1)*1000))
            np.testing.assert_array_equal(new,old)
    if native:
        proof = dict(sha256=run['sha256'],matched=labels.size,radar_sigma=flow.RADAR_SIGMA,
                     p95_ms=np.percentile(timings,95,axis=0).tolist())
        print('Last horizon',proof)
        (folder/'forecast_verified.json').write_text(json.dumps(proof))
    print(folder,labels.size,'labels matched')
    (folder/'verified.json').write_text(json.dumps(dict(sha256=run['sha256'],matched=labels.size)))


if __name__=='__main__':
    verify(Path(sys.argv[1]))
