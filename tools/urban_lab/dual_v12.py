"""Ablate a second radar estimate with exactly the v12d semantic grids."""
from pathlib import Path
import json
from time import perf_counter
import cv2
import numpy as np
from .stream_features import sensors, rasterize, DATA
from . import stream_flow as flow
from .student_report import alert_delta,read


def main():
    cv2.setNumThreads(1)
    folder = Path('work/lab-next15/v12d')
    reference = read(Path('work/lab-next14/v11e/stream.json'))['future']
    run = read(folder/'stream.json')
    assert flow.PERSISTENT_MARGIN and flow.RADAR_SIGMA==run['radar_sigma']
    labels = np.load(folder/'stream-labels.npy',mmap_mode='r')
    tables = sensors._load_nuscenes_sensor_tables(DATA)
    primary,narrow,timings = {},{},[]
    kernel = cv2.getGaussianKernel(7,1.55,cv2.CV_32F)
    for row,a in zip(run['frames'],labels,strict=True):
        token = row['token']
        if token not in reference['tokens']:
            continue
        x = rasterize(tables,token)[0]
        primary[token] = flow.rollout(a,x,True,True)
        start = perf_counter()
        velocity = flow.radar_velocity(x,True,True,kernel=kernel)
        narrow[token] = flow.rollout(a,x,speed=velocity)
        timings.append((perf_counter()-start)*1000)
    control = flow.evaluate(narrow,True)
    union = flow.evaluate(primary,True,alternate={t:v[0] for t,v in narrow.items()})
    assert union['flow']==run['future']['flow']
    out = dict(sha256=run['sha256'],additional_motion_p95_ms=float(np.percentile(timings,95)),
               narrow=alert_delta(reference['alerts'],control['alerts']),
               dual=alert_delta(reference['alerts'],union['alerts']),alerts=union['alerts'])
    for key in ('narrow','dual'):
        print(key,out[key]['original_priority_event'],out[key]['shifted_priority_event'])
    (folder/'dual.json').write_text(json.dumps(out,indent=2))


if __name__=='__main__':
    main()
