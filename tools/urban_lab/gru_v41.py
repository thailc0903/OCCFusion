"""Scene-disjoint training of a bounded recurrent correction to measured Doppler."""
import hashlib
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import cv2
import torch
from torch.nn import functional as F
from . import stream_flow as flow
from .stream_features import DATA,rasterize,read_packet,sensors
from .residual_v4 import MicroGRU,relative_velocity
from .stream_model import StreamNet,StreamSession,calibrate_head
from tools.forecasting.flow_gt import AnnotationFlowIndex,DYNAMIC_CLASS_IDS
from .experiment import SPLITS

ROOT = Path('work/lab-next15/v12d')
OUT = Path('work/v41')


def groups():
    def windows(key):
        return [r for r in json.loads((SPLITS/(key+'_manifest.json')).read_bytes())['windows'] if r['status']=='ready']
    rows = windows('train')
    scenes = sorted({w['scene'] for w in rows})
    if len(scenes)<3 or set(scenes)&{w['scene'] for w in windows('validation')}:
        raise ValueError('Invalid split')
    return scenes[:-2],scenes[-2:],rows


def target(index,window):
    token = window['anchor_token']
    nxt = window['future'][0]['sample_token']
    T = np.linalg.inv(index.global_from_lidar(token))
    dt = (index.lidar_timestamp_us(nxt)-index.lidar_timestamp_us(token))*1e-6
    if not .2<dt<.8:
        raise ValueError('Unexpected supervision interval')
    later = index.boxes_in_anchor(nxt,T)
    y = np.zeros((200,200,3),'f')
    for key,b in index.boxes_in_anchor(token,T).items():
        if key not in later or b.class_id not in DYNAMIC_CLASS_IDS:
            continue
        v = (later[key].center-b.center)/dt
        if np.linalg.norm(v)>40:
            continue
        center = b.center[:2]*2+99.5
        pad = np.ceil(np.linalg.norm(b.size_wlh[:2])+1)
        lo = np.maximum(0,np.floor(center-pad).astype(int))
        hi = np.minimum(200,np.ceil(center+pad).astype(int))
        if (hi<=lo).any():
            continue
        x,z = np.mgrid[lo[0]:hi[0],lo[1]:hi[1]]
        inside = (np.abs((np.stack([x,z],-1)-center)@b.rotation[:2,:2]*.5)<=b.half_extents_xyz[:2]+.12).all(-1)
        y[x[inside],z[inside]] = [*v[:2],1]
    return y


class Features:
    def __init__(self):
        self.tables = sensors._load_nuscenes_sensor_tables(DATA)
        ck = torch.load(ROOT/'model.pt',map_location='cpu',weights_only=True)
        model = StreamNet(ck['spatial'],ck['lidar_gate'])
        model.load_state_dict(ck['state'])
        calibrate_head(model,.6,.35)
        self.net = StreamSession(model).network
        self.net.head[1].register_forward_hook(self.pool)

    def pool(self,module,inputs,out):
        self.feature = F.avg_pool2d(out,4).float()

    @torch.no_grad()
    def read(self,token):
        x = rasterize(self.tables,token,read_packet(self.tables,token,2))[0]
        self.net(torch.as_tensor(x[None],device='cuda').half().contiguous(memory_format=torch.channels_last))
        return self.feature,x


def sequences(rows):
    seq = []
    for w in sorted(rows,key=lambda w:(w['scene'],w['anchor_timestamp_us'])):
        if seq and (seq[-1]['scene']!=w['scene'] or w['anchor_timestamp_us']-seq[-1]['anchor_timestamp_us']>750000):
            yield seq
            seq = []
        seq.append(w)
    if seq:
        yield seq


def train():
    if flow.RADAR_SIGMA!=1.9 or not flow.WEIGHTED_RADAR:
        raise ValueError('Use tools/run_v41.sh train for matched radar flags')
    torch.manual_seed(41)
    cv2.setNumThreads(1)
    OUT.mkdir(exist_ok=True,parents=True)
    tr,dev,rows = groups()
    extractor = Features()
    index = AnnotationFlowIndex(DATA)
    samples = []
    for seq in sequences(rows):
        items = []
        for w in seq:
            h,x = extractor.read(w['anchor_token'])
            radar = flow.radar_velocity(x,True,True)
            y = target(index,w)
            items.append((h,torch.as_tensor(radar,device='cuda'),torch.as_tensor(y,device='cuda')))
        samples.append((seq[0]['scene'],items))
    print('loaded',len(rows),tr,dev,flush=True)
    model = MicroGRU().cuda()
    optimizer = torch.optim.AdamW(model.parameters(),lr=.002)
    best = float('inf')
    log = []
    for epoch in range(21):
        results = []
        for fitting in (True,False):
            values = []
            with torch.set_grad_enabled(fitting and epoch>0):
                for scene,items in samples:
                    if (scene in tr)!=fitting:
                        continue
                    state = torch.zeros(1,8,50,50,device='cuda')
                    for i in range(0,len(items),5):
                        state = state.detach()
                        loss = 0.
                        for features,speed,y in items[i:i+5]:
                            residual,state = model.pooled(features,state)
                            delta = residual[0].permute(1,2,0)
                            moving = speed.square().sum(-1)>0
                            mask = (y[...,2]>0)&moving
                            err = (relative_velocity(speed,delta)-y[...,:2]).square().sum(-1).add(.01).sqrt()
                            loss = loss+(err*mask).sum()/mask.sum().clamp_min(1)+.04*delta.square().mean()
                        loss = loss/len(items[i:i+5])
                        if fitting and epoch:
                            optimizer.zero_grad()
                            loss.backward()
                            torch.nn.utils.clip_grad_norm_(model.parameters(),1)
                            optimizer.step()
                        values.append(loss.detach())
            results.append(float(torch.stack(values).mean()))
        log.append(results)
        if results[1]<best:
            best,selected = results[1],epoch
            torch.save(dict(format='relative_v41',state=model.state_dict()),OUT/'gru.pt')
        print(epoch,results,flush=True)
    report = dict(training=tr,development=dev,windows=len(rows),loss=log,selected=selected,sigma=flow.RADAR_SIGMA,
                  sha256=hashlib.sha256((OUT/'gru.pt').read_bytes()).hexdigest(),
                  student=hashlib.sha256((ROOT/'model.pt').read_bytes()).hexdigest(),
                  peak_mib=torch.cuda.max_memory_allocated()/2**20,downstream_allowed=False)
    (OUT/'training.json').write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=='__main__':
    train()
