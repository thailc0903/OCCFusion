"""Compare all three small-network replays and the three full FP16 runs."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

from tools import evaluate_occupancy as occ

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(os.getenv('RAV25_STREAM_OUTPUT','.'))
pytestmark = pytest.mark.skipif(not os.getenv('RAV25_STREAM_OUTPUT'),reason='Needs CUDA stream outputs')
NAMES=('stream','stream-paced','stream4d')


def read(p):
    return json.loads(p.read_bytes())


@pytest.fixture(scope='module')
def manifest():
    return read(ROOT/'work_dirs/benchmark_mini_val/manifest.json')['frames']


@pytest.fixture(scope='module')
def runs():
    return {name:(read(OUT/name/'stream.json'),np.load(OUT/name/'stream-labels.npy',mmap_mode='r')) for name in NAMES}


@pytest.mark.parametrize('i',range(81))
def test_all_sensor_inputs_are_causal(runs,manifest,i):
    prev=None
    for report,grids in runs.values():
        r=report['frames'][i]
        assert (r['token'],r['scene'],r['frame']) == tuple(manifest[i][k] for k in ('sample_token','scene','frame_index'))
        assert r['ages_us'] and all(0<=v<=150000 for v in r['ages_us'].values())
        if prev is not None:
            assert prev==r['ages_us']
        prev=r['ages_us']
        assert grids[i].shape==(200,200,16) and grids[i].dtype==np.uint8 and grids[i].max()<17
        assert r['total_ms']==pytest.approx(r['prep_ms']+r['gpu_with_copy_ms']+r.get('forecast_ms',0))


@pytest.mark.parametrize('name',NAMES)
def test_frozen_metrics_and_protocol(name,runs,manifest):
    report,grids=runs[name]
    checkpoint = OUT/('long.pt' if name=='stream4d' else 'stream.pt')
    assert report['sha256']==hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    assert report['analysis_only_no_vehicle_control'] and not report['downstream_allowed']
    assert report['train_frames']==323 and len(grids)==len(report['frames'])==81
    assert len(report['training_loss'])==(96 if name=='stream4d' else 24)
    assert report['training_loss'][-1]<report['training_loss'][0]
    totals = np.zeros((2,17,17),dtype=np.int64)
    for i,row in enumerate(manifest):
        gt=occ.sparse_to_dense(np.load(row['gt_path'],allow_pickle=False))[0]
        totals[int(row['frame_index']==0)]+=occ.confusion_statistics(grids[i],gt)
    for key,mat in zip(('matched','startup','all'),[totals[0],totals[1],totals.sum(0)]):
        assert occ.summarize(mat)==report['metrics'][key]
    for k,t in report['timing_ms'].items():
        np.testing.assert_allclose([t['median'],t['p95']],np.percentile([r[k] for r in report['frames'][1:]],[50,95]))
    if name!='stream':
        response=[r['response_ms'] for r in report['frames']]
        assert report['schedule']['missed']==sum(x>100 for x in response)
        assert report['schedule']['hz']==10 and report['schedule']['response_ms']['p95']==pytest.approx(np.percentile(response,95))


def test_future_metrics(runs):
    report=runs['stream4d'][0]
    future=report['future']
    assert len(future['tokens'])==len(set(future['tokens']))==26
    assert set(future['tokens'])<={r['token'] for r in report['frames']}
    assert len(future['occupancy'])==3
    for item in future['occupancy']:
        assert item==occ.summarize(item['confusion_matrix'])
    for name in ('ADE_m','FDE_m','pooled_dynamic_epe_mps'):
        assert np.isfinite(future['flow'][name]) and future['flow'][name]>=0


@pytest.mark.parametrize('i',range(6))
def test_online_pair(i,manifest):
    expected=manifest[i+3]['sample_token']
    grids=[]
    for name in ('online-reference','online','online-exact'):
        report=read(OUT/name/'online_benchmark_report.json')
        assert report['analysis_only_no_vehicle_control'] and report['fp16']
        frame=report['frames'][i]
        assert frame['sample_token']==expected and frame['total_ms']>=frame['forward_ms']
        assert report['optimized']==(name!='online-reference')
        assert report['projection_policy']==('per_frame' if name=='online-exact' else 'fixed_rig_approximation')
        grids.append(np.load(OUT/name/(expected+'.npy'),allow_pickle=False))
    assert all(y.shape==(200,200,16) and y.dtype==np.uint8 and y.max()<=16 for y in grids)
    # FP16 and softmax can differ at rounding boundaries. Exact projection uses different poses.
    assert np.mean(grids[0]!=grids[1])<.001
