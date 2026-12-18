"""Paired GPU adapter parity on the exact same sensor packets."""
import os
import json
from time import perf_counter
from pathlib import Path
import numpy as np
from .simulation import scene,flight
from .telemetry import CausalTelemetryRingBuffer
from .engine import StreamNet3D,DEFAULT


def main():
    os.environ.pop('DRONE_V4_CHROMA',None)
    os.environ.pop('DRONE_V4_GRU',None)
    base = StreamNet3D(DEFAULT,'cuda',False)
    os.environ.update(DRONE_V4_CHROMA='1',DRONE_V4_GAMMA='[0,0,0,0]',DRONE_V4_GRU='zero')
    test = StreamNet3D(DEFAULT,'cuda',False)
    d = Path('work/v4')
    model = json.loads((d/'adapter.json').read_bytes())
    if base.sha!=model['student_sha256']:
        raise ValueError('Checkpoint changed')
    os.environ.pop('DRONE_V4_GRU')
    os.environ['DRONE_V4_GAMMA'] = json.dumps(model['gamma'])
    fitted = StreamNet3D(DEFAULT,'cuda',False)
    ring = CausalTelemetryRingBuffer()
    timings = []
    changed = 0
    for i,lines in enumerate(flight(scene(),32,0)):
        for line in lines:
            ring.push(line)
        f = ring.anchor(1000000+100000*i)
        preds = {}
        ms = {}
        for k in np.roll([0,1,2],i):
            net = [base,test,fitted][k]
            start = perf_counter()
            preds[k] = net.predict(f['lidar'],f['radar'],f['camera'])
            ms[k] = (perf_counter()-start)*1000
        np.testing.assert_array_equal(preds[0][0],preds[1][0])
        np.testing.assert_array_equal(preds[0][2],preds[1][2])
        assert not test.residual.any()
        changed += int((preds[0][0]!=preds[2][0]).sum())
        timings.append([ms[0],ms[1],ms[2]])
    result = dict(zero_mismatches=0,frames=len(timings),changed=changed,
                  median_ms=np.median(timings,axis=0).tolist(),p95_ms=np.percentile(timings,95,axis=0).tolist())
    (d/'parity.json').write_text(json.dumps(result))
    print(result)


if __name__=='__main__':
    main()
