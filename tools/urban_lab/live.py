"""Paced local inference. Publish just the newest result, never sensor bytes."""
import argparse
import base64
import hashlib
import json
import os
import struct
import zlib
from pathlib import Path
from time import perf_counter, sleep, time

import cv2
import numpy as np
import torch

from .stream_features import DATA, frames, rasterize, read_packet, sensors
from .stream_model import StreamNet, StreamSession, calibrate_head, check_training
from .stream_flow import ADAPTIVE_RADAR, DIAGONAL, DYNAMIC, EXTENDED, LOCAL_RADAR, MOTION_GUARD, PROPAGATE, WEIGHTED_RADAR, radar_velocity, rollout


COLORS = np.array([[30,22,13],[143,108,77],[74,188,255]], np.uint8)
TOP_LUT = np.zeros(256,dtype=np.uint8)
TOP_LUT[1:17] = 1+DYNAMIC[1:17].astype(np.uint8)
# Encode height in the high bits of nonempty cells. Reducing each
# contiguous column then selects the highest occupied palette entry.
HEIGHTS = np.tile(np.arange(16,dtype=np.uint8)*4,(40000,1))


def _chunk(kind, data):
    return struct.pack('>I',len(data))+kind+data+struct.pack('>I',zlib.crc32(kind+data))


# Fixed 200x200, three RGB palette entries. Avoid expanding to 120 kB BGR per frame.
_HEADER = (b'\x89PNG\r\n\x1a\n' +
           _chunk(b'IHDR',struct.pack('>IIBBBBB',200,200,8,3,0,0,0)) +
           _chunk(b'PLTE',COLORS[:,::-1].tobytes()))
_END = _chunk(b'IEND',b'')


def image(labels):
    # Highest occupied voxel in each vertical column, y points up.
    if labels.shape!=(200,200,16) or labels.dtype!=np.uint8:
        raise ValueError('Expected 200x200x16 uint8 labels')
    flat = labels.reshape(-1,16)
    palette = cv2.LUT(flat,TOP_LUT)
    codes = cv2.add(palette,HEIGHTS,mask=cv2.compare(flat,0,cv2.CMP_NE))
    index = cv2.reduce(codes,1,cv2.REDUCE_MAX).reshape(200,200) & 3
    rows = np.empty((200,201),dtype=np.uint8)
    rows[:,0] = 0  # PNG scanline filter None
    rows[:,1:] = index.T[::-1]
    png = _HEADER+_chunk(b'IDAT',zlib.compress(rows,1))+_END
    return base64.b64encode(png).decode('ascii')


def requested(root):
    try:
        stamp = (root/'live.request').stat().st_mtime
        return -.1 <= time()-stamp < 12
    except FileNotFoundError:
        return False


class ReplayLease:
    """After admission use elapsed monotonic time since the last observed renewal."""
    def __init__(self, root):
        self.path = root/'live.request'
        self.stamp = None
        self.until = 0.

    def active(self):
        try:
            stamp = self.path.stat().st_mtime_ns
        except FileNotFoundError:
            return False
        if self.stamp != stamp:
            remaining = 12 - max(0.,time()-stamp/1e9)
            self.until = perf_counter()+remaining
            self.stamp = stamp
        return perf_counter() < self.until


def stream(checkpoint, root, cycles, free_bias, capture, demand=False, robust=False, consensus=False,dynamic_bias=0.,predecode=False,mirror=False,history_count=0):
    cv2.setNumThreads(1)
    groups = frames()
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    check_training(state,groups)
    model = StreamNet(spatial=state.get('spatial',False),lidar_gate=state.get('lidar_gate',False))
    model.load_state_dict(state['state'])
    calibrate_head(model,free_bias,dynamic_bias)
    fused = os.getenv('URBAN_FUSED_LABELS')=='1'
    native = None
    if os.getenv('URBAN_NATIVE_HORIZON')=='1':
        from .last_horizon import compile_forecast
        native = compile_forecast()
    session = StreamSession(model,capture,mirror,fused=fused)
    tables = sensors._load_nuscenes_sensor_tables(DATA)
    started = perf_counter()
    packets = []
    for row in groups['validation']:
        packet = read_packet(tables,row['token'],history_count)
        if predecode:
            # Recorded replay only. Each frame is rasterized independently, without GT.
            packet = rasterize(tables,row['token'],packet)[0]
        staged = session.stage(packet) if predecode and capture else None
        packets.append((row,packet,staged))
    torch.cuda.synchronize()
    print(json.dumps(dict(predecode=predecode,mirror=mirror,history=history_count,preload_s=perf_counter()-started,
                          checkpoint=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),local_radar=LOCAL_RADAR,
                          weighted_radar=WEIGHTED_RADAR,adaptive_radar=ADAPTIVE_RADAR,
                          motion_guard=MOTION_GUARD,spatial=state.get('spatial',False),propagate=PROPAGATE,
                          lidar_gate=state.get('lidar_gate',False),
                          diagonal=DIAGONAL,
                          extended=EXTENDED,
                          slow_fill=os.getenv('URBAN_SLOW_FILL')=='1',
                          radar_sigma=float(os.getenv('URBAN_RADAR_SIGMA','1.55')),
                          fused_labels=fused,
                          native_horizon=bool(native),
                          staged_mib=sum(s.numel()*s.element_size() for _,_,s in packets if s is not None)/2**20)),flush=True)
    root.mkdir(parents=True, exist_ok=True)
    temp = root / f'.live-{os.getpid()}.tmp'
    # Prime the graph, radar filters and PNG encoder before starting the clock.
    # Only synthetic input is used. No replay prediction is cached.
    warm_start = perf_counter()
    # Queue the small D2H transfer on the same CUDA stream as inference.
    # A single pinned buffer is safe because rollout and image() consume
    # each view synchronously before the next frame overwrites the buffer.
    host = torch.empty((200,200,16),dtype=torch.uint8,pin_memory=True)
    ready = torch.cuda.Event()
    labels = host.numpy()
    blank = np.zeros((24,200,200),dtype='f')
    for _ in range(4):
        host.copy_(session.launch(blank),non_blocking=True)
        ready.record()
        ready.synchronize()
    warm_future,_ = rollout(labels,blank,robust,consensus,last_only=True)
    image(labels)
    image(warm_future[-1])
    print(json.dumps(dict(warmup_s=perf_counter()-warm_start,pinned_output=True)),flush=True)
    history = []
    lease = ReplayLease(root)
    origin = perf_counter()
    for cycle in range(cycles):
        start = origin + cycle*len(packets)*.1
        times,slowest = [],None
        for i,(row,packet,staged) in enumerate(packets):
            if demand and i%10 == 0 and not lease.active():
                print(json.dumps(dict(stop='lease_expired',cycle=cycle,frame=i)),flush=True)
                return
            due = start + i*.1
            if perf_counter() >= due+.1:
                continue
            sleep(max(0.,due-perf_counter()))
            wake = perf_counter()
            raster = packet if predecode else rasterize(tables,row['token'],packet)[0]
            pending = session.launch(staged if staged is not None else raster)
            host.copy_(pending,non_blocking=True)
            ready.record()
            speed = radar_velocity(raster,robust,consensus)
            ready.synchronize()
            predicted = perf_counter()
            if native:
                last = native(labels,raster,speed)
            else:
                last = rollout(labels,raster,robust,consensus,last_only=True,speed=speed)[0][-1]
            pictures = [image(labels),image(last)]
            # The host can step WSL wall time while replay is running. Preserve the
            # full monotonic delay since the scheduled tick, including late wakeup.
            published = time()*1000
            elapsed = 1000*(perf_counter()-due)
            seq = cycle*len(packets)+i
            result = dict(scene=row['scene'],frame=row['frame'],cycle=cycle,robust_radar=robust,
                          due_monotonic_ms=due*1000,
                          published_monotonic_ms=due*1000+elapsed,
                          consensus=consensus,predecoded=predecode,sequence=seq,due_ms=published-elapsed,
                          published_ms=int(published),response_ms=round(elapsed,2),pictures=pictures)
            # Reuse serialized history instead of encoding up to eight images per tick.
            current = json.dumps(result,separators=(',',':')).encode('ascii')
            temp.write_bytes(current[:-1]+b',"history":['+b','.join(history)+b']}')
            temp.replace(root/'live.json')
            history = [*history[-3:],current]
            times.append(1000*(perf_counter()-due))
            if native and times[-1]>=65:
                print(json.dumps(dict(sequence=seq,wake_ms=(wake-due)*1000,
                                      inference_and_radar_ms=(predicted-wake)*1000,
                                      forecast_and_render_ms=elapsed-(predicted-due)*1000,
                                      worker_ms=times[-1])),flush=True)
            if slowest is None or times[-1]>slowest['worker_ms']:
                slowest = dict(sequence=seq,worker_ms=times[-1],rendered_ms=elapsed)
        skipped = len(packets)-len(times)
        print(json.dumps(dict(cycle=cycle,p95=float(np.percentile(times,95)) if times else None,
                              skipped=skipped,slowest=slowest,missed=skipped+sum(t>=100 for t in times))),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--mirror',action='store_true')
    parser.add_argument('--history',type=int,choices=range(4),default=0)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--root',type=Path,default=Path(os.getenv('VIEWER_STATE_ROOT','work/viewer')))
    parser.add_argument('--cycles',type=int,default=1)
    parser.add_argument('--free-bias',type=float,default=0.)
    parser.add_argument('--dynamic-bias',type=float,default=0.)
    parser.add_argument('--cuda-graph',action='store_true')
    parser.add_argument('--robust-radar',action='store_true')
    parser.add_argument('--consensus',action='store_true')
    parser.add_argument('--demand',action='store_true')
    parser.add_argument('--predecode',action='store_true')
    args = parser.parse_args()
    if not args.demand or requested(args.root):
        stream(args.checkpoint,args.root,args.cycles,args.free_bias,args.cuda_graph,args.demand,args.robust_radar,args.consensus,args.dynamic_bias,args.predecode,args.mirror,args.history)
