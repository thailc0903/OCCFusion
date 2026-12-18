"""Run Next.js production Playwright suites in distinct, disposable QA workspaces."""
import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import socket
import sqlite3
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch
import zipfile

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.check_web_readiness import build_info
from tools.check_web_benchmark import verify_export
from tools.check_web_review import stop
from tools import check_web_cameras, check_web_csrf, check_web_detection, check_web_detection_benchmark
from web.backend.app.config import Settings
from web.backend.tests.job_support import settings_to_file

WEB = ROOT / 'web/frontend'
WORK = ROOT / 'work'
HOST = '127.0.0.1'
API = f'http://{HOST}:8018'
URL = f'http://{HOST}:3018'
SPECS = {
    'drone': ('drone-live',),
    'review': ('coordinates', 'evaluation', 'pipeline-live', 'pipeline-v2', 'review', 'viewer'),
    'jobs': ('jobs',),
    'benchmark': ('benchmark',),
    'smoke': ('jobs-smoke',),
    'urban': ('urban-lab',),
}
BROWSER = {
    'csrf': check_web_csrf,
    'detection': check_web_detection,
    'detection-benchmark': check_web_detection_benchmark,
    'cameras': check_web_cameras,
    'detection-smoke': check_web_detection,
}
GPU = ('smoke', 'detection-smoke')
VAL = ('infer_mini_cuda_v2', 'infer_mini_val_scene0103_f1', 'eval_mini_val_scene0103_f1')
COPIES = {
    'drone': (),
    'urban': ('infer_mini_cuda_v2',),
    'review': (*VAL, 'infer_mini_check', 'infer_mini_cuda', 'eval_existing_missing_gt'),
    'benchmark': (*VAL, 'benchmark_mini_val', 'radar_startup_audit.json'),
    'jobs': ('infer_mini_cuda_v2', 'eval_existing_missing_gt'),
    'smoke': (),
    'csrf': (),
    'detection': (),
    'detection-smoke': (),
    'cameras': ('benchmark_detection_mini_val',),
    'detection-benchmark': ('benchmark_detection_mini_val', 'benchmark_mini_val', 'radar_startup_audit.json'),
}


def provision(group, qa, env, *, local_state=None):
    runs = qa / 'runs'
    runs.mkdir()
    for name in COPIES[group]:
        src = ROOT / 'work_dirs' / name
        (shutil.copytree if src.is_dir() else shutil.copyfile)(src, runs / name)
    if group == 'review':
        for name in ('auth_tamper', 'auth_negative'):
            shutil.copytree(runs / VAL[0], runs / name)
    if group == 'csrf':
        shutil.copytree(ROOT / 'work_dirs' / VAL[0], runs / 'prediction')
    elif group in BROWSER:
        shutil.copytree(ROOT / 'work_dirs' / VAL[1], runs / 'occupancy')
    if group in ('detection', 'detection-smoke'):
        shutil.copytree(ROOT / 'work_dirs' / VAL[2], runs / 'occupancy_evaluation')
        env['VIEWER_JOB_PROFILES'] = str(ROOT / 'web/centerpoint_profiles.json')
    if group == 'cameras':
        saved = WORK / 'centerpoint-smoke-wyp1nl__/runs/infer_job_65e1b30833e343c3b434da8dc71423f9'
        shutil.copytree(saved, runs / 'detection')
    roots = json.dumps([str(runs)])
    settings = qa / 'settings.json'
    gpu_lock = WORK / 'inference-worker/gpu.lock' if group in GPU else qa / 'gpu.lock'
    env.update(
        VIEWER_CONFIG=str(ROOT / 'web/viewer.config.json'),
        VIEWER_RUNS_ROOT=str(runs), VIEWER_STATE_ROOT=str(local_state or qa / 'state'),
        VIEWER_EVALUATION_ROOTS=roots, VIEWER_BENCHMARK_ROOTS=roots,
        VIEWER_ALLOWED_ORIGINS=json.dumps([URL, API]), VIEWER_URL=URL,
        VIEWER_JOB_TEST_MODE='real-smoke' if group in GPU else 'fixture',
        VIEWER_GPU_LOCK=str(gpu_lock), VIEWER_JOB_TEST_SETTINGS=str(settings),
        VIEWER_E2E_RUNS_ROOT=str(runs), VIEWER_E2E_BENCHMARK_ROOT=str(runs),
        VIEWER_E2E_OUTPUT=str(qa), VIEWER_E2E_EVIDENCE=str(qa),
    )
    if group == 'jobs':
        with patch.dict(os.environ, env):
            settings_to_file(Settings.load(), settings)
    credentials = {}
    for role in ('engineer', 'reviewer'):
        name = 'qa_' + role
        password = secrets.token_urlsafe(28)
        subprocess.run([sys.executable, 'tools/create_viewer_user.py', '--username', name,
                        '--role', role, '--password-stdin'], cwd=ROOT, env=env, check=True,
                       input=password + '\n', text=True, stdout=subprocess.DEVNULL)
        credentials[f'VIEWER_E2E_{role.upper()}_USERNAME'] = name
        credentials[f'VIEWER_E2E_{role.upper()}_PASSWORD'] = password
    if group == 'cameras':
        with (qa / 'source-registration.json').open('w') as log:
            subprocess.run([sys.executable, 'tools/register_camera_source.py', '--run-id', 'detection',
                            '--state-root', qa / 'state'], cwd=ROOT, env=env, check=True, stdout=log)
    return credentials


def redact(path, credentials):
    if not path.exists():
        return
    data = path.read_text()
    for key, value in credentials.items():
        if key.endswith('_PASSWORD'):
            data = data.replace(value, '[redacted]')
    # Playwright includes request headers in error stacks and JSON diagnostics.
    data = re.sub(r'(?i)((?:set-cookie|cookie|x-csrf-token|authorization):\s*)[^\r\n"\\]+',
                  r'\1[redacted]', data)
    path.write_text(data)


def run_browser(group, qa, env, credentials, restart):
    suite = BROWSER[group]
    engineer = credentials['VIEWER_E2E_ENGINEER_PASSWORD']
    reviewer = credentials['VIEWER_E2E_REVIEWER_PASSWORD']
    browser_env = dict(env, VIEWER_E2E_URL=URL,
                       CSRF_QA_ROOT=str(ROOT), CSRF_QA_OUTPUT=str(qa), CSRF_QA_PASSWORD=engineer,
                       CAMERA_ROOT=str(ROOT), CAMERA_OUT=str(qa), CAMERA_PASSWORD=engineer,
                       CAMERA_REVIEW_PASSWORD=reviewer, DET_ROOT=str(ROOT), DET_OUT=str(qa),
                       DET_RUNS=str(qa / 'runs'), DET_PASSWORD=engineer, DET_REVIEW_PASSWORD=reviewer,
                       DET_MODE='real' if group in GPU else 'fixture')
    cache = ROOT / '.cache'
    if (cache / 'ms-playwright').is_dir():
        browser_env.setdefault('PLAYWRIGHT_BROWSERS_PATH', str(cache / 'ms-playwright'))
    libs = cache / 'browser-libs/usr/lib/x86_64-linux-gnu'
    if libs.is_dir():
        browser_env['LD_LIBRARY_PATH'] = str(libs) + os.pathsep + env.get('LD_LIBRARY_PATH', '')
    script = qa / 'browser.cjs'
    script.write_text(suite.BROWSER)
    log = qa / 'playwright.log'
    with log.open('wb') as fp:
        result = subprocess.run(['node', script], cwd=ROOT, env=browser_env, stdout=fp, stderr=subprocess.STDOUT)
    redact(log, credentials)
    result.check_returncode()
    if suite == check_web_detection:
        return dict(passed=True)
    with httpx.Client(base_url=API, timeout=180, trust_env=False) as client:
        session = '/api/auth/session'
        csrf = client.get(session).json()['csrf_token']
        client.post('/api/auth/login', json=dict(username='qa_engineer', password=engineer),
                    headers={'X-CSRF-Token': csrf, 'Origin': API}).raise_for_status()
        if group == 'csrf':
            paths = (session, '/api/runs/prediction/review', '/api/jobs')
            before = [client.get(path).raise_for_status().json() for path in paths]
            restart()
            assert before == [client.get(path).raise_for_status().json() for path in paths]
            client.post('/api/auth/logout', headers={'X-CSRF-Token': before[0]['csrf_token']}).raise_for_status()
            with sqlite3.connect(qa / 'state/viewer.sqlite3') as db:
                assert db.execute('SELECT COUNT(*),SUM(inference_launch_count) FROM inference_jobs').fetchone() == (2, 0)
                assert db.execute('SELECT COUNT(*) FROM inference_workers').fetchone() == (0,)
        else:
            name, path = (('camera', '/api/runs/detection/cameras/review') if group == 'cameras'
                          else ('detection', '/api/collections/benchmark_detection_mini_val/review'))
            exported = suite.verify_zip(qa / (name + '-collection-approved.zip'))
            restart()
            info = client.get(path).raise_for_status().json()
            assert info['approval_valid'] and info['fingerprint'] == exported['fingerprint']
            assert any(event['action'] == 'export' for event in info['events'])
    return dict(passed=True, restart=True)


def wait_health(origin, process):
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline and process.poll() is None:
        try:
            response = httpx.get(origin + '/api/health', timeout=5, trust_env=False)
            if response.status_code == 200:
                return response.json()['workspace_id']
        except httpx.HTTPError:
            pass
        time.sleep(.5)
    raise RuntimeError(f'Check service log for {origin}')


def verify_restart(group, qa, credentials, restart):
    with httpx.Client(base_url=API, timeout=180, trust_env=False) as client:
        def get(path):
            return client.get(path).raise_for_status().json()

        session = '/api/auth/session'
        csrf = get(session)['csrf_token']
        client.post('/api/auth/login',
                    json=dict(username='qa_engineer', password=credentials['VIEWER_E2E_ENGINEER_PASSWORD']),
                    headers={'X-CSRF-Token': csrf, 'Origin': API}).raise_for_status()
        route = {'urban': '/api/urban-lab','review': '/api/runs/infer_mini_cuda_v2/review',
                 'benchmark': '/api/collections/benchmark_mini_val/review'}.get(group, '/api/jobs')
        if group == 'drone':
            route = '/api/drone/snapshot?fingerprint='+(qa/'fingerprint.txt').read_text()
        before = get(route)
        restart()
        assert get(session)['user']['username'] == 'qa_engineer'
        assert get('/api/health')['model_modules_loaded'] is False
        after = get(route)
        if group == 'drone':
            assert after['review']['approval_valid'] and before['frame']==after['frame']
            assert not after['frame']['downstream_allowed']
        elif group == 'urban':
            assert after['review']['approval_valid'] and before['review']['events']==after['review']['events']
            assert before['fingerprint']==after['fingerprint'] and not after['report']['downstream_allowed']
        elif group in ('review', 'benchmark'):
            assert after['approval_valid'] and before['events'] == after['events']
            if group == 'benchmark':
                evidence = verify_export(qa / 'collection-approved.zip', after)
                (qa / 'zip-verification.json').write_text(json.dumps(evidence, indent=2))
            else:
                with zipfile.ZipFile(qa / 'approved-export.zip') as archive:
                    assert json.loads(archive.read('manifest.json'))['fingerprint_sha256'] == after['fingerprint']
                    for name in ('occupancy.npz', 'metadata.json', 'report.json', 'bev.png'):
                        src = ROOT / 'work_dirs' / VAL[0] / name
                        assert hashlib.sha256(archive.read(name)).digest() == hashlib.sha256(src.read_bytes()).digest()
                val = get('/api/runs/infer_mini_val_scene0103_f1/review')
                assert val['approval_valid'] and val['revision_number'] == 2
        else:
            jobs = after['jobs']
            assert jobs == before['jobs'], 'Changed job fields after restart: '+str([
                (a['id'],[k for k in a if a[k]!=b.get(k)]) for a,b in zip(before['jobs'],jobs) if a!=b])
            if group == 'smoke':
                assert len(jobs) == 1 and jobs[0]['status'] == 'succeeded'
                assert jobs[0]['execution_mode'] == 'real' and jobs[0]['inference_launch_count'] == 1
            else:
                assert {j['status'] for j in jobs} == {'failed', 'canceled', 'succeeded'}, 'Incomplete fixture states'
                assert all(j['execution_mode'] == 'fixture' or not j['inference_launch_count'] for j in jobs), 'Unexpected job mode'


def run_group(group, qa, frontend, env):
    if group == 'drone':
        env = dict(env, DRONE_V3_ROOT=str(qa))
        sample = WORK/'drone-v3/live.json'
        (qa/'live.json').write_bytes(sample.read_bytes() if sample.exists() else json.dumps(dict(
            schema='drone_v3',analysis_only_no_vehicle_control=True,downstream_allowed=False,
            sequence=1,us=100000,xyz=[0,0,20],angles=[0,0,0],simulated=True,ages={},tier=0,
            seed_ms=1,lidar=0,radar=0,missing=['camera'],seed='')).encode())
    if group == 'urban' and env.get('VIEWER_TEST_LIVE') == '1':
        # Keep time spent waiting on other GPU experiments out of the browser timeout.
        import fcntl
        lane = WORK / 'inference-worker/gpu.lock'
        lane.parent.mkdir(parents=True,exist_ok=True)
        with lane.open('a+') as handle:
            fcntl.flock(handle,fcntl.LOCK_EX)
    with ExitStack() as stack:
        local_state = None
        if group=='drone' and env.get('DRONE_QA_LIVE')=='1':
            live_dir = stack.enter_context(tempfile.TemporaryDirectory(prefix='drone-qa-'))
            shutil.copyfile(qa/'live.json',Path(live_dir)/'live.json')
            env['DRONE_V3_ROOT'] = live_dir
            local_state = stack.enter_context(tempfile.TemporaryDirectory(prefix='drone-state-'))
        if group=='urban' and env.get('VIEWER_TEST_LIVE')=='1':
            env['URBAN_REPLAY_DIR']=stack.enter_context(tempfile.TemporaryDirectory(prefix='urban-replay-'))
            if env.get('URBAN_QA_LOCAL_STATE')=='1':
                # Keep the full auth and review DB on WSL's local filesystem
                # across the application restart, avoiding DrvFS SQLite locks.
                local_state = stack.enter_context(tempfile.TemporaryDirectory(prefix='urban-state-'))
        credentials = provision(group, qa, env, local_state=local_state)
        def launch(name, *cmd):
            log = stack.enter_context((qa / (name + '.log')).open('ab'))
            process = subprocess.Popen(cmd, env=env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            stack.callback(stop, process)
            return process

        api_command = [sys.executable, '-m', 'uvicorn', 'web.backend.app.main:app',
                       '--host', HOST, '--port', '8018']
        backend = launch('backend', *api_command)
        def restart():
            stop(backend)
            wait_health(API, launch('backend', *api_command))
        server = launch('frontend', 'node', WEB / 'node_modules/next/dist/bin/next', 'start',
                        frontend, '--hostname', HOST, '--port', '3018')
        if wait_health(API, backend) != wait_health(URL, server):
            raise RuntimeError('Next.js points to a different workspace')
        worker = None
        if group == 'urban' and env.get('VIEWER_TEST_LIVE') == '1':
            launch('replay', sys.executable, '-u', 'tools/lab_replay_worker.py')
        if group in GPU:
            with (qa / 'intent.json').open('x') as fp:
                json.dump(dict(scene='scene-0103', frame=1, max_jobs=1), fp)
            worker = launch('worker', sys.executable, '-u', 'tools/run_inference_worker.py', '--max-jobs', '1')
        elif group == 'detection':
            worker = launch('worker', sys.executable, '-u', '-c', """
from web.backend.app.config import Settings
from web.backend.app.database import Database
from web.backend.app.job_worker import Worker
from web.backend.tests.detection_support import FixtureDetectionCommands
settings = Settings.load()
Worker(Database(settings.state_directory), settings, FixtureDetectionCommands()).run(max_jobs=1)
""")
        if group in BROWSER:
            outcome = run_browser(group, qa, env, credentials, restart)
            if worker and worker.wait(timeout=30) != 0:
                raise RuntimeError('Worker exited with error')
            return outcome

        report = qa / 'browser-results.json'
        specs = [name + '.spec.ts' for name in SPECS[group]]
        command = ['node', 'node_modules/@playwright/test/cli.js', 'test', *specs,
                   '--output', qa / 'results', '--reporter=list,json', '--retries=0']
        with (qa / 'playwright.log').open('wb') as log:
            result = subprocess.run(command, env=dict(env, **credentials, PLAYWRIGHT_JSON_OUTPUT_FILE=str(report)),
                                    cwd=WEB, stdout=log, stderr=subprocess.STDOUT)
        for path in (qa / 'playwright.log', report):
            redact(path, credentials)
        stats = json.loads(report.read_text())['stats']
        passed = (result.returncode == 0 and stats['expected'] > 0
                  and not any(stats[k] for k in ('unexpected', 'flaky', 'skipped')))
        if passed:
            if worker and worker.wait(timeout=30) != 0:
                raise RuntimeError('Worker exited with error')
            verify_restart(group, qa, credentials, restart)
        return dict(passed=passed, restart=passed, **stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frontend', type=Path, help='Reuse a QA production build targeting port 8018')
    groups = [*SPECS, *BROWSER]
    parser.add_argument('--groups', nargs='+', choices=groups, default=[g for g in groups if g not in GPU],
                        help='Explicit smoke or detection-smoke submits one real CUDA job per group')
    args = parser.parse_args()
    if len(args.groups) != len(set(args.groups)):
        parser.error('Duplicate groups')
    expected = {name + '.spec.ts' for group in SPECS.values() for name in group}
    if expected != {p.name for p in (WEB / 'e2e').rglob('*.spec.ts')}:
        parser.error('Update SPECS to match e2e/*.spec.ts')
    WORK.mkdir(exist_ok=True)
    for port in (3018, 8018):
        with socket.socket() as sock:
            if sock.connect_ex((HOST, port)) == 0:
                parser.error(f'Port {port} is busy')
    output = Path(tempfile.mkdtemp(prefix='next-e2e-', dir=WORK))
    print(output, flush=True)
    env = dict(os.environ, VIEWER_API_ORIGIN=API, VIEWER_NEXT_DIST_DIR='.next',
               VIEWER_START_WORKER='0', NEXT_TELEMETRY_DISABLED='1')
    env['PATH'] = str(ROOT / '.cache/toolchains/node/bin') + os.pathsep + env['PATH']
    frontend = args.frontend.resolve() if args.frontend else output / 'frontend'
    if not args.frontend:
        frontend.mkdir()
        for name in ('app', 'components', 'lib', 'public'):
            shutil.copytree(WEB / name, frontend / name)
        for name in ('tsconfig.json', 'package.json', 'package-lock.json', 'next.config.mjs', 'next-env.d.ts'):
            shutil.copyfile(WEB / name, frontend / name)
        (frontend / 'node_modules').symlink_to(WEB / 'node_modules', target_is_directory=True)
        subprocess.run(['npm', 'run', 'build'], cwd=frontend, env=env, check=True)
    summary = dict(build=build_info(frontend / '.next', API), groups={})
    for group in args.groups:
        prefix = 'job-smoke-' if group == 'smoke' else group + '-qa-'
        qa = Path(tempfile.mkdtemp(prefix=prefix, dir=WORK))
        print(group, qa, flush=True)
        try:
            outcome = run_group(group, qa, frontend, env.copy())
        except Exception as exc:
            outcome = dict(passed=False, error=str(exc))
        summary['groups'][group] = dict(directory=str(qa), **outcome)
        print(group, outcome, flush=True)
        (output / 'summary.json').write_text(json.dumps(summary, indent=2))
    return int(not all(g['passed'] for g in summary['groups'].values()))


if __name__ == '__main__':
    raise SystemExit(main())
