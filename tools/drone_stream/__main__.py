"""Loopback telemetry station, packet generator and self-contained demo."""
import argparse
import os
import json
import socket
import time
import queue
from collections import deque
from PIL import Image
from pathlib import Path
import cv2
import numpy as np
from .simulation import scene,flight,SOURCE
from .telemetry import CausalTelemetryRingBuffer,parse_packet
from .engine import Engine,StreamNet3D,DEFAULT,cached_teacher,save


def receive(protocol,port,bind='127.0.0.1'):
    if protocol=='udp':
        with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET,socket.SO_RCVBUF,1024*1024)
            sock.bind((bind,port))
            print('Ready listen udp',flush=True)
            if os.getenv('DRONE_V4_FEC')=='1':
                from .fec_v4 import receive as receive_fec
                yield from receive_fec(iter(lambda:sock.recv(65535),b''))
                return
            while True:
                yield sock.recv(65535)
    else:
        from websockets.sync.server import serve
        from threading import Thread
        pending = queue.Queue(32)
        def client(ws):
            ws.socket.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
            for message in ws:
                for line in message.splitlines():
                    if line:
                        pending.put(line)
        with serve(client,bind,port,max_size=4_000_000,origins=[None]) as server:
            Thread(target=server.serve_forever,daemon=True).start()
            print('Ready listen ws',flush=True)
            try:
                while True:
                    yield pending.get()
            finally:
                server.shutdown()


def packet_groups(lines,*,parsed=False,fec_stats=None):
    # One explicit watermark per scan. Flush even when the last modality drops.
    current = []
    raw,parts = [],[]
    size = 0
    for line in lines:
        try:
            if len(line)>4_000_000:
                continue
            row = parse_packet(line)
            if not isinstance(row,dict):
                continue
            if row.get('v')==3 and row.get('kind')=='tick' and type(row.get('us')) is int and 0<=row['us']<2**53:
                if fec_stats is not None and parsed and parts:
                    from .network import recover
                    recovered = recover(raw,parts,row['us'])
                    if recovered:
                        current.append(recovered)
                        fec_stats[recovered['kind']]+=1
                yield row['us'],None if row.get('erased') is True and not current else current,row.get('simulated') is True
                raw,parts = [],[]
                current = []
                size = 0
            elif fec_stats is not None and row.get('kind')=='xor':
                if len(parts)<3 and len(line)<=65507:
                    parts.append(row)
            elif len(current)<128 and size+len(line)<=12_000_000:
                size += len(line)
                if fec_stats is not None:
                    raw.append(((line.encode() if isinstance(line,str) else line).rstrip(b'\n'),row))
                current.append(row if parsed else line)
        except (ValueError,UnicodeError,RecursionError):
            continue


def replay(source,args):
    for i,lines in enumerate(flight(source,args.frames,args.loss,args.seed,args.hz)):
        yield 1_000_000+round(i*1e6/args.hz),lines,True


def preloaded(source,args,*,compact=False,micro=False):
    """Repeat a closed flight with monotone sample ids, not predictions."""
    if not 2<=args.frames<=18001:
        raise ValueError('Preload supports 2 to 18001 ticks')
    from .network import compact_record
    def prepare(lines):
        if micro:
            from .fec_v4 import pack_sensor
            return [pack_sensor(line) for line in lines]
        return [compact_record(line) for line in lines] if compact else lines
    if args.frames<=1000:
        return [(t,prepare(lines),sim) for t,lines,sim in replay(source,args)]
    if args.loss:
        raise ValueError('Cyclic preload requires zero loss. Use live generation for random loss.')
    packets = list(flight(source,301,0,args.seed,args.hz))
    # Simulation emits seq and us together, before any sensor payload.
    templates = []
    for i,packet in enumerate(packets):
        tag = f'"seq":{i},"us":{1_000_000+round(i*1e6/args.hz)},'
        parts = [line.split(tag,1) for line in prepare(packet)]
        if not all(len(row)==2 for row in parts):
            raise ValueError('Simulation header mismatch')
        templates.append(parts)
    def cycles():
        for i in range(args.frames):
            t = 1_000_000+round(i*1e6/args.hz)
            header = f'"seq":{i},"us":{t},'
            current = templates[1+(i-1)%300 if i else 0]
            yield t,[a+header+b for a,b in current],True
    return cycles()


def send(source,args):
    from contextlib import ExitStack
    with ExitStack() as stack:
        if args.protocol=='udp':
            sock = stack.enter_context(socket.socket(socket.AF_INET,socket.SOCK_DGRAM))
            def write(line):
                data = line.encode()
                if len(data)>65507:
                    raise ValueError('Oversize UDP record, select WebSocket')
                sock.sendto(data,('127.0.0.1',args.port))
        else:
            from websockets.sync.client import connect
            client = stack.enter_context(connect(f'ws://127.0.0.1:{args.port}',proxy=None,compression=None))
            client.socket.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
            write = client.send
        channel = None
        profile = os.getenv('DRONE_QA_CHANNEL')
        if profile in ('plain','xor','compact'):
            from .network import Channel
            channel = Channel(args.seed,args.loss,profile!='plain',profile=='compact')
            args.loss = 0.
        micro = os.getenv('DRONE_V4_FEC')=='1'
        if micro:
            if args.protocol!='udp' or profile or not args.preload or args.loss:
                raise ValueError('Use preloaded UDP with --loss 0 and no legacy impairment')
            from .fec_v4 import encode,BurstChannel
            burst = BurstChannel(args.seed)
            previous = None
        packed_ws = args.protocol=='ws' and not profile and args.preload and os.getenv('DRONE_V41_PACK_WS')=='1'
        packets = preloaded(source,args,compact=profile=='compact' or packed_ws,micro=micro) if args.preload else replay(source,args)
        start = time.monotonic()
        for i,(t,lines,_) in enumerate(packets):
            time.sleep(max(0,start+i/args.hz-time.monotonic()))
            if channel:
                delay,lines = channel.scan(lines,t)
                time.sleep(delay*.001)
            tick = json.dumps(dict(kind='tick',v=3,us=t,simulated=True))+'\n'
            if micro:
                packets4,previous = encode((''.join(lines)+tick).encode(),i,previous)
                for packet in burst.transmit(packets4):
                    sock.sendto(packet,('127.0.0.1',args.port))
                marker = b'END4'+i.to_bytes(8,'big')+t.to_bytes(8,'big')
                sock.sendto(marker,('127.0.0.1',args.port))
                if os.getenv('DRONE_V41_LANES')=='32':
                    # The watermark is outside the protected payload. A second
                    # copy never publishes another frame (receive checks seq).
                    time.sleep(.001)
                    sock.sendto(marker,('127.0.0.1',args.port))
            elif args.protocol=='ws':
                write(''.join(lines)+tick)
            else:
                for line in lines:
                    write(line)
                write(tick)
        print(json.dumps(dict(send_monotonic_ms=start*1000,ticks=args.frames,protocol=args.protocol,packed_ws=packed_ws,
                              channel=channel.stats() if channel else None,burst=burst.count if micro else None)))


def keep_warm(stop):
    """Optional latency/power tradeoff on laptops with aggressive downclocking."""
    import torch
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        interval = .002 if os.getenv('DRONE_V42_PRIORITY')=='1' else .003
        while not stop.wait(interval):
            if stream.query():
                torch.cuda._sleep(2000000)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('mode',choices=('demo','listen','send'))
    p.add_argument('--protocol',choices=('udp','ws'),default='udp')
    p.add_argument('--bind',default='127.0.0.1',help='Receiver address on isolated lab network')
    p.add_argument('--port',type=int,default=9876)
    p.add_argument('--frames',type=int,default=301)
    p.add_argument('--hz',type=float,default=10.)
    p.add_argument('--loss',type=float,default=.05)
    p.add_argument('--seed',type=int,default=12)
    p.add_argument('--preload',action='store_true',help='Prepare simulated packets before timed demo')
    p.add_argument('--single-pass',action='store_true',help='Disable CUDA mirror augmentation')
    p.add_argument('--root',type=Path,default=Path('work/drone-v3'))
    p.add_argument('--checkpoint',type=Path,default=DEFAULT)
    p.add_argument('--calibration',type=Path,help='Held-out NPZ with logits, truth, regions')
    p.add_argument('--device',choices=('cuda','cpu','geometry'),default='cuda')
    p.add_argument('--simulated',action='store_true',help='Label a received simulation')
    p.add_argument('--dynamic-scene',help='v4 measured mini scene in the first LiDAR frame')
    args = p.parse_args()
    cv2.setNumThreads(1)
    if args.dynamic_scene:
        if args.mode=='listen' or args.frames>1000:
            p.error('Use a bounded demo or sender for dynamic scenes')
        from .simulation import sequence
        source = sequence(args.dynamic_scene)
    else:
        source = scene() if args.mode!='listen' else None
    if args.mode=='send':
        return send(source,args)
    student = None if args.device=='geometry' else StreamNet3D(args.checkpoint,args.device,not args.single_pass)
    provider = cached_teacher(SOURCE,source[0],source[-1]) if source and not args.dynamic_scene else None
    table = None
    if args.calibration:
        from .safety import calibrate
        with np.load(args.calibration) as c:
            table = calibrate(c['logits'],c['truth'],c['regions'])
    engine = Engine(args.root,student,provider,bool(source) or args.simulated,table)
    buffer = CausalTelemetryRingBuffer()
    from collections import Counter
    recovered,stale = Counter(),Counter()
    fec = args.simulated and os.getenv('DRONE_QA_CHANNEL') in ('xor','compact')
    groups = replay(source,args) if source else packet_groups(receive(args.protocol,args.port,args.bind),
                                           parsed=True,fec_stats=recovered if fec else None)
    samples = deque(maxlen=36000)
    timeline = deque(maxlen=36000)
    processed = 0
    late = 0
    response = []
    missing = {}
    prep = time.monotonic()
    if args.preload:
        if not source:
            p.error('Preload requires demo or send')
        groups = preloaded(source,args)
    if student and args.device=='cuda':
        # Prime CUDA, rendering and flow on synthetic blank input, without
        # updating the causal buffer, teacher, map, tracker or safety state.
        blank = np.zeros((180,320,3),'uint8'),np.eye(3),np.eye(4)
        if os.getenv('DRONE_V42_PNG')=='1':
            # Initialise codecs before advertising readiness to the sender.
            # No measurement is consumed or published here.
            import io
            from .engine import png,SEMANTIC
            jpeg = io.BytesIO()
            Image.fromarray(blank[0]).save(jpeg,format='JPEG')
            jpeg.seek(0)
            with Image.open(jpeg) as im:
                im.load()
            png(np.zeros((200,200),np.uint8),SEMANTIC)
            if os.getenv('DRONE_V4_GUARD')=='1':
                from tools.urban_lab.risk_v4 import temporal_guard
                empty = np.zeros((200,200),bool)
                temporal_guard(empty,empty,(empty,empty),empty)
        for _ in range(3):
            engine.inference.submit(student.predict,np.empty((0,4)),np.empty((0,6)),blank).result()
    import gc
    # Only defer cyclic collection for the bounded replay. Live receivers
    # need regular collection throughout a potentially unbounded session.
    defer_gc = (source and args.preload or
                args.mode=='listen' and 0<args.frames<=18001 and args.simulated) and gc.isenabled()
    gc.collect()
    if defer_gc:
        gc.disable()
    warmer = None
    if args.device=='cuda' and os.getenv('DRONE_KEEP_WARM')=='1':
        from threading import Thread, Event
        stop = Event()
        warmer = Thread(target=keep_warm,args=(stop,),daemon=True)
        warmer.start()
    started = time.monotonic()
    wall_ms = time.time()*1000
    if source:
        print('Ready demo',flush=True)
    try:
        for i,(t,lines,simulated) in enumerate(groups):
            engine.simulation |= simulated
            if source:
                time.sleep(max(0,started+i/args.hz-time.monotonic()))
            begin = time.monotonic()
            if lines is None:
                buffer.counters['erased']+=1
                if not source and args.frames>0 and i+1>=args.frames:
                    break
                continue
            for line in lines:
                try:
                    buffer.push(line)
                except (ValueError,TypeError,OverflowError,KeyError,OSError,RecursionError,Image.DecompressionBombError):
                    buffer.counters['invalid']+=1
            if t<=buffer.last:
                continue
            frame = buffer.anchor(t)
            if frame:
                stale.update(k for k,age in frame['ages'].items() if age>0)
                record = engine.process(frame)
                processed += 1
                finished = time.monotonic()
                timeline.append((i,begin*1000,finished*1000,record['processing_ms'],record.get('inference_ms',0)))
                if source:
                    ms = 1000*(finished-started-i/args.hz)
                    late += int(ms>=100)
                    response.append(ms)
                    if ms>=65 and (i<1000 or (late<=10 and ms>=100)):
                        print(json.dumps(dict(tick=i,response_ms=ms,seed_ms=record['seed_ms'],
                                              inference_ms=record.get('inference_ms'),
                                              processing_ms=record['processing_ms'])),flush=True)
                for sensor in record['missing']:
                    missing[sensor] = missing.get(sensor,0)+1
                samples.append([record['seed_ms'],record.get('inference_ms',0),record['processing_ms']])
                if args.frames>1000 and (i+1)%600==0:
                    save(args.root,'progress.json',dict(tick=i,frames=processed,late=late if source else None,
                         elapsed_s=time.monotonic()-started,processing_ms=record['processing_ms']))
            if not source and args.frames>0 and i+1>=args.frames:
                break
    finally:
        if warmer:
            warm_failed = not warmer.is_alive()
            stop.set()
            warmer.join()
        if defer_gc:
            gc.enable()
        engine.close()
    if warmer and warm_failed:
        raise RuntimeError('GPU keep-warm thread failed during capture')
    if not samples:
        raise RuntimeError('No usable frames')
    summary = dict(analysis_only_no_vehicle_control=True,downstream_allowed=False,frames=processed,
                   keep_warm=bool(warmer),monotonic_ms=started*1000,wall_ms=wall_ms,device=args.device,mirror=student.mirror if student else False,seed=args.seed,
                   hz=args.hz if source else None,loss=args.loss if source else None,
                   dynamic_scene=args.dynamic_scene,chromatic=getattr(student,'chromatic',False),
                   missing=missing,recovered=recovered,stale=stale,processing_window=len(samples),preload_s=started-prep if args.preload else 0.,
                   replay_response_ms=dict(p95=float(np.percentile(response,95)),maximum=max(response),
                                           at_least_100_ms=late) if response else None,
                   input_ticks=i+1,elapsed_s=time.monotonic()-started,counters=dict(buffer.counters),
                   p95_ms=dict(zip(['seed','inference','processing'],np.percentile(samples,95,axis=0).tolist())))
    if student and student.gru_sha:
        summary['convgru'] = dict(sha256=student.gru_sha,relative_gain=student.relative_gain)
        summary['student'] = student.sha
        fast = student.lift.fast_stream
        summary['graph_priority'] = fast.priority if fast is not None else 0
        summary['fast_png_requested'] = os.getenv('DRONE_V42_PNG')=='1'
    if os.getenv('DRONE_V4_FEC')=='1':
        from .fec_v4 import LANES
        summary['fec_lanes'] = LANES
    save(args.root,'summary.json',summary)
    if args.frames>0:
        save(args.root,'timeline.json',list(timeline))
    print(summary)


if __name__=='__main__':
    main()
