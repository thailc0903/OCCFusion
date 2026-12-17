"""Independent paired audit of full precision OCCFusion per-frame projection runs."""
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

ROOT=Path(os.getenv('RAV25_GPU_OUTPUT','.'))
pytestmark=pytest.mark.skipif(not os.getenv('RAV25_GPU_OUTPUT'),reason='Needs the paired full FP32 outputs')


def read(p):
    return json.loads(p.read_bytes())


@pytest.fixture(scope='module')
def pair():
    return [(ROOT/name,read(ROOT/name/'manifest.json'),read(ROOT/name/'progress.json')['frames'])
            for name in ('occupancy','fast-fp32')]


def test_protocol(pair):
    a,b=[v['prediction_provenance'] for _,v,_ in pair]
    for key in ('precision','autocast','tf32','batch_size','checkpoint','config_source_sha256','resolved_config_sha256',
                'dataset_table_hashes','dataset_version','device'):
        assert a[key]==b[key]
    assert b['runtime']=='exact_projection_csr_and_stable_voxel_packing'
    assert pair[0][1]['identity_sha256']!=pair[1][1]['identity_sha256']
    assert pair[0][1]['frames']==pair[1][1]['frames']


@pytest.mark.parametrize('index',range(81))
def test_new_exact_frame(pair,index):
    arrays=[]
    for folder,manifest,rows in pair:
        item=manifest['frames'][index]
        token=item['sample_token']
        row=rows[token]
        if item['frame_index']==0:
            assert row['status']=='failed' and 'No radar sweep at or before' in row['error']['message']
            continue
        assert row['status']=='success'
        path=Path(row['prediction_dir'])/'occupancy.npz'
        assert path.parent.parent==(folder/'frames'/token).resolve()
        assert hashlib.sha256(path.read_bytes()).hexdigest()==row['prediction_sha256']
        report=Path(row['evaluation_dir'])/'evaluation.json'
        assert hashlib.sha256(report.read_bytes()).hexdigest()==row['evaluation_sha256']
        frame,=read(report)['frames']
        assert frame['sample_token']==token and frame['prediction_sha256']==row['prediction_sha256']
        assert frame['reference_check']['passed']
        with np.load(path,allow_pickle=False) as data:
            arrays.append(data['labels'])
    if arrays:
        assert np.mean(arrays[0]!=arrays[1])<.001


def test_timings_and_accuracy(pair):
    reports=[read(folder/'benchmark_report.json') for folder,_,_ in pair]
    for (folder,_,_),report in zip(pair,reports):
        assert report['reference_check']['passed']
        from tools.urban_lab.session_audit import occupancy_forwards
        rows=occupancy_forwards(folder,report)
        if folder.name!='occupancy' or len(report['sessions'])==1:
            assert report['current_invocation']['predictions_new']==79
        warm=[float(r['forward_s']) for r in rows if r['warmup']=='False']
        stats=report['latency_all_invocations']['excluding_marked_warmup']
        assert len(warm)==79-sum(s['predictions_new']>0 for s in report['sessions'])
        np.testing.assert_allclose(np.percentile(warm,[50,95]),[stats['median_s'],stats['p95_s']])
    for key in ('occupancy_iou','semantic_miou'):
        assert reports[0]['metrics'][key]==pytest.approx(reports[1]['metrics'][key],abs=.0001)
