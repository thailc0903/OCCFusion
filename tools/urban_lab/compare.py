"""Produce a portable comparison of saved benchmarks. No model or viewer writes."""
import argparse
import csv
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from tools import evaluate_occupancy as occ

ROOT = Path(__file__).resolve().parents[2]


def read(path):
    return json.loads(path.read_bytes())


def select(data,*keys):
    return {key:data[key] for key in keys}


def check(condition,message):
    if not condition:
        raise ValueError(message)


def metrics(data):
    return select(data,'occupancy_iou','semantic_miou','valid_voxel_count')


def flow(data):
    return select(data,'pooled_dynamic_epe_mps','ADE_m','FDE_m','moving_ADE_m','moving_FDE_m')


def suite(path):
    root=ET.parse(path)
    for group in root.iter('testsuite'):
        check(not any(int(group.get(k,0)) for k in ('errors','failures','skipped')),str(path))
    names=[(r.get('classname'),r.get('name')) for r in root.iter('testcase') if r.get('classname')]
    check(len(names)>0 and len(set(names))==len(names),'Missing or duplicate tests in '+str(path))
    return dict(passed=len(names),seconds=float(root.find('testsuite').get('time')),
                evidence=path.parent.name+'/'+path.name)


def browser_reports(files):
    result={}
    for path in files:
        for k,g in read(path)['groups'].items():
            directory=Path(g['directory'])
            result[k]=dict(passed=g['passed'],evidence=directory.name,playwright=g.get('expected',0),
                           build=read(path)['build']['build_id'])
            if 'expected' in g and g['passed']:
                check(not g['flaky'] and not g['unexpected'] and not g['skipped'],k)
                result[k]['specs']=[r['file'] for r in read(directory/'browser-results.json')['suites']]
            if k in ('smoke','detection-smoke') and g['passed']:
                job=read(directory/'latest-job.json')
                check(job['execution_mode']=='real' and job['inference_launch_count']==1 and
                      job['status']=='succeeded',k)
                result[k]['job']=select(job,'execution_mode','inference_launch_count','status','evaluation_status')
    check(len(result)==10 and all(r['passed'] for r in result.values()),'E2E incomplete')
    specs=[name for g in result.values() for name in g.get('specs',[])]
    check(sorted(specs)==sorted(p.name for p in (ROOT/'web/frontend/e2e').glob('*.spec.ts')),'Spec coverage')
    return result


def benchmark(folder,lab,baseline,stream):
    before=read(baseline)
    det=read(folder/'detection/benchmark_report.json')
    occupancy=read(folder/'occupancy/benchmark_report.json')
    after=read(lab/'urban/report.json')
    gpu=read(lab/'urban-gpu/report.json')
    audit=read(lab/'urban/audit.json')
    temporal=read(folder/'temporal.json')
    check(before['temporal']['protocol_fingerprint']==temporal['protocol_fingerprint'],'Temporal protocol')
    check(after['split']==gpu['split'] and after['priority_fit']==gpu['priority_fit'],'CPU/GPU protocol')
    data=dict(baseline=baseline.name,run=folder.name,device=stream['device'],
              analysis_only_no_vehicle_control=True,downstream_allowed=False,
              priority_fit=after['priority_fit'],coverage_before=before['urban']['cpu']['coverage'],
              coverage_after=after['coverage'],set_sizes=after['set_sizes'],
              risk_before=before['urban']['audit']['counts'],
              risk_after=select(audit,'counts','priority_counts','static_violations','speed_violations'),
              offsets=select(audit['shifted'],'counts','priority_counts'),
              calibration={k:select(audit[k],'sample_count','ece','nll_top1','brier_top1') for k in ('before','after')},
              top_cases=[select(w,'scene_name','anchor_frame_index') for w in sorted(after['windows'],
                         key=lambda w:-w['hard_case_scoring']['total_hard_case_score'])[:5]])
    check(data['risk_before']==audit['counts'],'Raw alerts must be unchanged')
    for name,source,fields in [('detection',det,['mAP','NDS','per_class_ap']),
                               ('occupancy',occupancy,['occupancy_iou','semantic_miou','per_class_semantic'])]:
        def extract(report):
            return dict(metrics=select(report['metrics'],*fields),
                        latency=report['latency_all_invocations']['excluding_marked_warmup'],
                        peak_bytes=report['allocator']['peak_allocated_bytes'])
        data[name]=dict(before=extract(before[name]),after=extract(source))
    check(det['successful_frames']==81 and occupancy['successful_frame_count']==79,'Unexpected benchmark coverage')
    check([r['sample_token'] for r in occupancy['missing_frames']]==[r['token'] for r in stream['frames']
           if r['frame']==0],'Fallback tokens')
    # Exact union of disjoint counts. Never claim that the full network produced fallback frames.
    optimized=read(folder/'fast-fp32/benchmark_report.json')
    check(optimized['reference_check']['passed'] and optimized['successful_frame_count']==79,'FP32 comparison')
    data['fp32']={}
    for k,r in [('occupancy',occupancy),('fast-fp32',optimized)]:
        with (folder/k/'timings.csv').open() as file:
            rows=[row for row in csv.DictReader(file) if row['status']=='success' and row['warmup']=='False']
        check(len(rows)==78,'Expected 78 warm frames')
        data['fp32'][k]=dict(metrics=metrics(r['metrics']),wall_s=r['current_invocation']['wall_s'],
           peak_mib=r['allocator']['peak_allocated_bytes']/2**20,
           timing_s={field:dict(zip(('median','p95'),np.percentile([float(row[field]) for row in rows],[50,95]).tolist()))
                     for field in ('preprocessing_s','forward_s','frame_wall_s')})
    mixed=occ.summarize(np.array(optimized['metrics']['confusion_matrix'])+
                        np.array(stream['metrics']['startup']['confusion_matrix']))
    data['mixed_79_plus_2']=metrics(mixed)
    data['temporal']={k:select(v,'window_count','warm_median_ms','warm_p95_ms','peak_allocated_bytes')
                      for k,v in [('before',before['temporal']),('after',temporal)]}
    data['lab']={}
    for key,run in [('before',before['urban']['cuda']),('after',gpu)]:
        data['lab'][key]=dict(timing_ms=run['timing_ms'],variants={k:dict(flow=flow(v['flow']),
                        occupancy=[metrics(r) for r in v['occupancy']]) for k,v in run['metrics'].items()})
    data['preview']={k:select(v,'with_io_ms','binary_bev_obstacle_iou','observed_fraction')
                     for k,v in [('before',before['urban']['preview']),('after',read(lab/'preview/preview.json'))]}
    data['video']={}
    for name in ('video-online','video-offline','replay-10hz'):
        v=read(lab/name/'video.json')
        data['video'][name]=dict(**select(v,'mode','verified_pairs','elapsed_s','decode_and_kernel_ms'),
                                schedule=v.get('schedule'),frame_count=len(v['frames']))
    data['online']={'before':select(before['online'],'warm_median_forward_ms','cold_frame_forward_ms')}
    source = read(folder/'occupancy/manifest.json')['frames'][3:9]
    progress = read(folder/'occupancy/progress.json')['frames']
    references = [read(Path(progress[item['sample_token']]['evaluation_dir'])/'evaluation.json')['metrics']['confusion_matrix']
                  for item in source]
    data['online']['fp32_matched_six']=metrics(occ.summarize(np.sum(references,axis=0)))
    for name in ('online-reference','online','online-exact'):
        runtime=read(folder/name/'online_benchmark_report.json')
        delta=[]
        matrix=np.zeros((17,17),dtype=np.int64)
        for item,row in zip(source,runtime['frames'],strict=True):
            check(row['sample_token']==item['sample_token'],'FP16 frame alignment')
            p=row['sample_token']+'.npy'
            pred=np.load(folder/name/p,allow_pickle=False)
            delta.append(float(np.mean(pred!=np.load(folder/'online-reference'/p,allow_pickle=False))))
            matrix+=occ.confusion_statistics(pred,occ.sparse_to_dense(np.load(item['gt_path'],allow_pickle=False))[0])
        data['online'][name]=dict(**select(runtime,'projection_policy','warm_median_forward_ms',
                                 'cold_frame_forward_ms','csr_cache_stats','frames'),
                                 warm_total_median_ms=float(np.median([r['total_ms'] for r in runtime['frames'][1:]])),
                                 max_disagreement=max(delta),metrics=metrics(occ.summarize(matrix)))
    data['streams']={}
    for name in ('stream','stream-paced','stream4d'):
        r=read(folder/name/'stream.json')
        data['streams'][name]=dict(**select(r,'sha256','train_frames','train_s','peak_mib','setup_s',
                                  'parameters','timing_ms','warm_missed_100ms'),schedule=r.get('schedule'),
                                  epochs=len(r['training_loss']),metrics={k:metrics(v) for k,v in r['metrics'].items()})
    data['streams']['stream4d']['future']=dict(occupancy=[metrics(v) for v in stream['future']['occupancy']],
                                             flow=flow(stream['future']['flow']))
    saved=before['stress']
    initial=read(folder/'stress/robustness_report.json')
    new=read(folder/'stress-bounded/robustness_report.json') if (folder/'stress-bounded').is_dir() else initial
    check(saved['evaluated_frames']==new['evaluated_frames'] and saved['seed']==new['seed'],'Unmatched stress test')
    data['stress']=[]
    for old in saved['results']:
        key=select(old,'config','scenario')
        current,=[r for r in new['results'] if select(r,'config','scenario')==key]
        ablation,=[r for r in initial['results'] if select(r,'config','scenario')==key]
        data['stress'].append(dict(**key,release_ms=current.get('cache_release_ms',[]),
                                  **{n:select(r,'iou_pct','miou_pct','median_latency_ms','peak_vram_mb')
                                     for n,r in [('before',old),('without_release',ablation),('after',current)]}))
    data['stress_implementation']=new.get('implementation')
    return data


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--lab',type=Path,required=True)
    p.add_argument('--baseline',type=Path,default=ROOT/'docs/EVAL_2026-12-16.json')
    p.add_argument('--junit',nargs='+',type=Path,required=True)
    p.add_argument('--browser',nargs='+',type=Path,required=True,help='summary.json paths in chronological order')
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    report=benchmark(args.run,args.lab,args.baseline,read(args.run/'stream4d/stream.json'))
    report['browser']=browser_reports(args.browser)
    report['suites']={path.stem:suite(path) for path in args.junit}
    check(len(args.junit)==len(report['suites']),'Duplicate JUnit group')
    report['totals']=dict(pytest=sum(g['passed'] for g in report['suites'].values()),
        playwright=sum(g['playwright'] for g in report['browser'].values()),
        separate_browser_flows=sum(not g['playwright'] for g in report['browser'].values()))
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(report['totals'])
