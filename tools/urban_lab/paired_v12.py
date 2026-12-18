"""Matched, paced CUDA trials from encoded inputs to all three forecast grids."""
from pathlib import Path
import json
import hashlib
from time import perf_counter,sleep
import cv2
import torch
import numpy as np
from .stream_features import DATA,read_packet,rasterize,sensors,frames
from .stream_model import StreamNet,StreamSession,check_training,calibrate_head
from . import stream_flow as flow


def prepare(folder,groups):
    ck = folder/'model.pt'
    run = json.loads((folder/'stream.json').read_bytes())
    assert run['sha256']==hashlib.sha256(ck.read_bytes()).hexdigest()
    state = torch.load(ck,map_location='cpu',weights_only=True)
    check_training(state,groups)
    net = StreamNet(state['spatial'],state['lidar_gate'])
    net.load_state_dict(state['state'])
    calibrate_head(net,.6,.35)
    assert [r['token'] for r in run['frames']]==[r['token'] for r in groups['validation']]
    kernel = cv2.getGaussianKernel(7,run.get('radar_sigma',1.55),cv2.CV_32F)
    return StreamSession(net,True,True,True),np.load(folder/'stream-labels.npy'),kernel


@torch.inference_mode()
def main():
    cv2.setNumThreads(1)
    groups = frames()
    root = Path('work/lab-next15')
    models = {p.name:prepare(p,groups) for p in [Path('work/lab-next14/v11e'),root/'v12d']}
    tables = sensors._load_nuscenes_sensor_tables(DATA)
    tokens = [r['token'] for r in groups['validation']]
    packets = [read_packet(tables,t,2) for t in tokens]
    host = torch.empty((200,200,16),dtype=torch.uint8,pin_memory=True)
    ready = torch.cuda.Event()
    results = []
    for name in ('v11e','v12d','v12d','v11e'):
        session,reference,kernel = models[name]
        for _ in range(4):
            session.predict(np.zeros((24,200,200),np.float32))
        samples = []
        output = np.empty_like(reference)
        start = perf_counter()
        for i,(t,p) in enumerate(zip(tokens,packets,strict=True)):
            due = start+i*.1
            sleep(max(0.,due-perf_counter()))
            x = rasterize(tables,t,p)[0]
            host.copy_(session.launch(x),non_blocking=True)
            ready.record()
            radar = flow.radar_velocity(x,True,True,kernel=kernel)
            ready.synchronize()
            output[i] = host.numpy()
            flow.rollout(output[i],x,speed=radar)
            samples.append(1000*(perf_counter()-due))
        np.testing.assert_array_equal(output,reference)
        result = dict(name=name,p95=float(np.percentile(samples,95)),maximum=max(samples),
                      missed=sum(t>=100 for t in samples))
        print(result,flush=True)
        results.append(dict(result,samples=samples))
    (root/'paired.json').write_text(json.dumps(results,indent=2))


if __name__=='__main__':
    main()
