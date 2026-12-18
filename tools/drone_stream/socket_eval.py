"""Launch an isolated local sender/receiver for the Playwright timing harness."""
import argparse
import os
import time
from contextlib import contextmanager
import json
from pathlib import Path
import selectors
import subprocess
import sys


@contextmanager
def cpu_load():
    stats = {}
    if os.getenv('DRONE_QA_CHANNEL') not in ('plain','xor','compact'):
        yield stats
        return
    batch = os.getenv('DRONE_QA_BATCH')=='1'
    script = """
import hashlib,time,sys,os
data = bytes(262144)
batch = sys.argv[2]=='1'
if batch:
    os.nice(10)
start = time.monotonic()
base = time.process_time()
print(start,os.nice(0),flush=True)
cycle = 0
while time.monotonic()-start<float(sys.argv[1]):
    if batch:
        # Yield to interactive work but repay any CPU debt on the next cycles.
        cycle += 1
        while time.process_time()-base<cycle*.005:
            hashlib.sha256(data).digest()
        time.sleep(max(0,start+cycle*.01-time.monotonic()))
        continue
    t = time.monotonic()
    while time.monotonic()-t<.005:
        hashlib.sha256(data).digest()
    time.sleep(max(0,t+.01-time.monotonic()))
"""
    with subprocess.Popen([sys.executable,'-c',script,'1900',str(int(batch))],stdout=subprocess.PIPE,text=True) as load:
        try:
            start,nice = map(float,load.stdout.readline().split())
            yield stats
            if load.poll() is not None:
                raise RuntimeError('Background load stopped prematurely')
            cpu = Path(f'/proc/{load.pid}/stat').read_text().split()
            stats.update(start_ms=start*1000,end_ms=time.monotonic()*1000,nice=nice,batch=batch,
                         cpu_s=(int(cpu[13])+int(cpu[14]))/os.sysconf('SC_CLK_TCK'))
        finally:
            load.terminate()


def monitored_send(command,receiver,timeout):
    """Stop an orphaned UDP producer if the reader exits with an error."""
    deadline = time.monotonic()+timeout
    with subprocess.Popen(command,stdout=subprocess.PIPE,text=True) as sender:
        try:
            while True:
                code = receiver.poll()
                if code not in (None,0):
                    raise RuntimeError(f'Receiver stopped during replay ({code})')
                remaining = deadline-time.monotonic()
                if remaining<=0:
                    raise subprocess.TimeoutExpired(command,timeout)
                try:
                    output,_ = sender.communicate(timeout=min(2.,remaining))
                except subprocess.TimeoutExpired:
                    continue
                if sender.returncode:
                    raise subprocess.CalledProcessError(sender.returncode,command)
                return output
        finally:
            if sender.poll() is None:
                sender.kill()
                sender.wait()


def run():
    p = argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--frames',type=int,required=True)
    p.add_argument('--loss',type=float,default=0.)
    p.add_argument('--port',type=int,default=19877)
    p.add_argument('--protocol',choices=('ws','udp'),default='ws')
    p.add_argument('--single-pass',action='store_true')
    a = p.parse_args()
    if not 2<=a.frames<=18001 or not 0<=a.loss<1 or (a.frames>1000 and a.loss and os.getenv('DRONE_QA_CHANNEL') not in ('plain','xor','compact')):
        p.error('Use 2 to 18001 frames. Long lossy runs require a channel profile.')
    common = ['--frames',str(a.frames),'--port',str(a.port),'--protocol',a.protocol]
    base = [sys.executable,'-m','tools.drone_stream']
    receiver = base+['listen','--simulated','--root',str(a.root)]+common
    if a.single_pass:
        receiver.append('--single-pass')
    with subprocess.Popen(receiver,stdout=subprocess.PIPE,text=True) as proc:
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(proc.stdout,selectors.EVENT_READ)
                if not selector.select(timeout=45) or not proc.stdout.readline().startswith('Ready listen'):
                    raise RuntimeError('Receiver failed to start')
            with cpu_load() as load:
                sent = monitored_send(base+['send','--preload','--loss',str(a.loss)]+common,
                                      proc,30+a.frames*.11)
                log,_ = proc.communicate(timeout=10)
            info = json.loads(sent.strip().splitlines()[-1])
            info['load'] = load
            if proc.returncode or info['ticks']!=a.frames:
                raise RuntimeError('Incomplete socket run')
            print(log)
            (a.root/'sender.json').write_text(json.dumps(info))
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()


if __name__=='__main__':
    run()
