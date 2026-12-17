"""Opt-in supervisor for fixed, local nuScenes replay jobs."""
import fcntl
import os
from pathlib import Path
import subprocess
import signal
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from web.backend.app.config import Settings


def main():
    state = Path(os.getenv('URBAN_REPLAY_DIR') or Settings.load().state_directory)
    lease = state/'live.request'
    lock = ROOT/'work/inference-worker/gpu.lock'
    lock.parent.mkdir(parents=True,exist_ok=True)
    python = os.environ.get('RAV25_PYTHON',str(Path.home()/'.venvs/rav25/bin/python'))
    checkpoint = os.environ.get('URBAN_CHECKPOINT','work/lab-next2/rot.pt')
    command = [python,'-u','-m','tools.urban_lab.live','--demand','--root',str(state),
               '--checkpoint',checkpoint,'--cycles',str(max(75,min(240,int(os.getenv('URBAN_SOAK_SECONDS','30'))//8+10))),
               '--history',os.getenv('URBAN_HISTORY','2'),
               '--free-bias',os.getenv('URBAN_FREE_BIAS','0.6'),
               '--dynamic-bias',os.getenv('URBAN_DYNAMIC_BIAS','0.35')]
    if os.getenv('URBAN_CUDA_GRAPH','1') == '1':
        command.append('--cuda-graph')
    if os.getenv('URBAN_ROBUST_RADAR','1') == '1':
        command.append('--robust-radar')
    if os.getenv('URBAN_CONSENSUS','1') == '1':
        command.append('--consensus')
    if os.getenv('URBAN_PREDECODE','1') == '1':
        command.append('--predecode')
    if os.getenv('URBAN_MIRROR','1') == '1':
        command.append('--mirror')
    while True:
        time.sleep(1)
        try:
            renewed = lease.stat().st_mtime
        except FileNotFoundError:
            continue
        if not -.1 <= time.time()-renewed < 12:
            continue
        with lock.open('a+') as handle:
            try:
                fcntl.flock(handle,fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            # Child inherits the lock even if the supervisor is stopped mid-frame.
            with subprocess.Popen(command, cwd=ROOT,pass_fds=(handle.fileno(),),
                                  env=dict(os.environ,OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')) as result:
                def terminate(*_):
                    result.terminate()
                    raise SystemExit
                previous = signal.signal(signal.SIGTERM,terminate)
                try:
                    result.wait()
                finally:
                    signal.signal(signal.SIGTERM,previous)
        if result.returncode:
            time.sleep(10)


if __name__ == '__main__':
    main()
