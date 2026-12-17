"""Compile a local review page from verified lab artifacts. No HTTP or model calls."""
import argparse
from base64 import b64encode
from io import BytesIO
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from tools.forecasting.flow_gt import DYNAMIC_CLASS_IDS


def image(rgb):
    buf = BytesIO()
    Image.fromarray(rgb.astype('uint8')).save(buf, format='PNG')
    return 'data:image/png;base64,' + b64encode(buf.getvalue()).decode('ascii')


def bev(labels, velocity=None):
    # Reduce Z by priority, preserving VRUs above car/road instead of taking max class ID.
    rgb = np.full((200, 200, 3), [15, 28, 43], dtype='uint8')
    for classes, color in [([11,12,13,14], [53,70,85]), ([1,8,15,16], [117,141,154]),
                           (DYNAMIC_CLASS_IDS,[38,203,180]), ([2,6,7],[255,174,77])]:
        rgb[np.isin(labels, classes).any(axis=-1)] = color
    vectors = []
    if velocity is not None:
        speed = np.hypot(velocity[...,0], velocity[...,1])
        taken = set()
        for x, y in zip(*np.nonzero(speed.max(axis=-1) >= .5)):
            cell = (x//3, y//3)
            if cell in taken:
                continue
            taken.add(cell)
            vx, vy = velocity[x,y,speed[x,y].argmax(),:2]
            vectors.append([int(x), int(199-y), round(float(vx),2), round(-float(vy),2)])
    return dict(src=image(np.rot90(rgb)), arrows=vectors)


def sensor_comparison(path):
    """Compare matched scenarios only. The CPU ensemble excludes model times."""
    rows = json.loads(path.read_bytes())['results']
    configs = ('CR', 'CL', 'CLR', 'ADAPTIVE_ENSEMBLE')
    cases = sorted({r['scenario'] for r in rows})
    counts = {r['frame_count'] for r in rows}
    if not cases or 'clean' not in cases or len(counts) != 1 or min(counts) <= 0:
        raise ValueError('Missing clean baseline or unequal sample counts')
    output = []
    for name in configs:
        selected = [r for r in rows if r['config'] == name]
        if sorted(r['scenario'] for r in selected) != cases:
            raise ValueError('Mismatched stress matrix')
        clean = next(r for r in selected if r['scenario'] == 'clean')
        worst = min(selected, key=lambda r: r['miou_pct'])
        output.append(dict(name=name, clean=clean['miou_pct'], worst=worst['miou_pct'],
                           scenario=worst['scenario'], frames=clean['frame_count'],
                           latency=None if name == 'ADAPTIVE_ENSEMBLE' else clean['median_latency_ms']))
    return output


def compile_page(directory, preview, out, video=None, stress=None, publish=None, stream=None):
    report = json.loads((directory/'report.json').read_bytes())
    if (report['downstream_allowed'] or report['review_status'] != 'pending_engineer_review'
            or report['analysis_only_no_vehicle_control'] is not True):
        raise ValueError('This page only accepts pending offline research reports')
    replay = json.loads((preview/'preview.json').read_bytes())
    with np.load(preview/'visibility.npz', allow_pickle=False) as f:
        states = f['states']
    lookup = {r['token']:i for i,r in enumerate(replay['frames'])}
    palette = np.array([[15,28,43],[54,98,116],[51,224,189],[139,95,195]], dtype='uint8')
    windows = []
    from .tracking import replay
    predictions = Path(__file__).resolve().parents[2]/'work_dirs/benchmark_detection_mini_val/predictions_nuscenes.json'
    tracks = replay(predictions) if predictions.is_file() else {}
    for row in report['windows']:
        token = row['anchor_sample_token']
        if len(token) != 32 or not all(c in '0123456789abcdef' for c in token):
            raise ValueError('Invalid artifact token')
        content = (directory/(token+'.npz')).read_bytes()
        if hashlib.sha256(content).hexdigest() != row['artifact_sha256']:
            raise ValueError('Forecast artifact mismatch')
        with np.load(BytesIO(content), allow_pickle=False) as data:
            maps = [bev(data['anchor'])]
            maps.extend(bev(l,v) for l,v in zip(data['forecast'],data['flow_mps']))
            risk = np.full((200,200,3), [15,28,43], dtype='uint8')
            risk[data['uncertain']] = [78,94,122]
            risk[data['shadow'] > .25] = [166,115,242]
            risk[data['ray_conflict'].astype(bool)] = [245,103,89]
            risk[data['footprint']] = [255,184,65]
            score = row['hard_case_scoring']
            windows.append(dict(scene=row['scene_name'], frame=row['anchor_frame_index'], token=token,
                                tracks=tracks.get(token,{}).get('tracks'),
                                maps=maps, preview=image(np.rot90(palette[states[lookup[token]]])),
                                risk=image(np.rot90(risk)), tags=score['odd_taxonomy_tags'],
                                artifact_sha256=row['artifact_sha256'],
                                score=score['total_hard_case_score'], exposure=row['oriented_exposure']))
    motion = []
    if video:
        with np.load(video/'pseudo4d.npz', allow_pickle=False) as f:
            for m in f['motion_pixels']:
                rgb = np.full((*m.shape,3), [15,28,43], dtype='uint8')
                rgb[np.isfinite(m)] = [46,81,105]
                rgb[m > 24] = [255,174,77]
                motion.append(dict(src=image(rgb), observed=bool(np.isfinite(m).any())))
    comparison = sensor_comparison(stress) if stress else []
    variants = []
    for name, data in report['metrics'].items():
        flow = data['flow']
        variants.append(dict(name=name, iou=100*np.mean([r['occupancy_iou'] for r in data['occupancy']]),
                             miou=100*np.mean([r['semantic_miou'] for r in data['occupancy']]),
                             epe=flow['pooled_dynamic_epe_mps'], ade=flow['ADE_m'], fde=flow['FDE_m']))
    audit_file = directory/'audit.json'
    audit = json.loads(audit_file.read_bytes()) if audit_file.is_file() else None
    summary = dict(coverage=report['coverage'], counts=audit['counts'] if audit else None,
                   ece=[audit[k]['ece'] for k in ('before','after')] if audit else None)
    if audit:
        summary.update(priority=audit.get('priority_counts'),set_sizes=report.get('set_sizes'))
        if audit.get('conservative'):
            summary['conservative'] = audit['conservative']
        if 'shifted' in audit:
            summary['shifted'] = {k:v for k,v in audit['shifted'].items() if k!='events'}
    if stream:
        s = json.loads(stream.read_bytes())
        if s['downstream_allowed'] or not s['analysis_only_no_vehicle_control']:
            raise ValueError('Expected an analysis-only stream')
        summary['stream'] = dict(timing_ms=s['timing_ms'],schedule=s.get('schedule'),
                                 mirror=s.get('mirror',False),focus=s.get('focus',False),history=s.get('history',0),
                                 frames=len(s['frames']),sha256=s['sha256'],free_bias=s.get('free_bias',0.),
                                 robust_radar=s.get('robust_radar',False),cuda_graph=s.get('cuda_graph',False),
                                 consensus=s.get('consensus',False),dynamic_bias=s.get('dynamic_bias',0.),
                                 iou=s['metrics']['all']['occupancy_iou'],miou=s['metrics']['all']['semantic_miou'])
        if 'future' in s:
            future = s['future']
            if set(future['tokens']) != {w['token'] for w in windows}:
                raise ValueError('Inconsistent evaluation windows')
            flow = future['flow']
            variants.append(dict(name='GPU nhẹ + radar',iou=100*np.mean([v['occupancy_iou'] for v in future['occupancy']]),
                                 miou=100*np.mean([v['semantic_miou'] for v in future['occupancy']]),
                                 epe=flow['pooled_dynamic_epe_mps'],ade=flow['ADE_m'],fde=flow['FDE_m']))
    payload = json.dumps(dict(schema='urban_review_v2', downstream_allowed=False,
                              analysis_only_no_vehicle_control=True,
                              windows=windows, motion=motion, comparison=comparison, variants=variants,
                              summary=summary),
                         allow_nan=False).replace('<', r'\u003c')
    template = Path(__file__).with_name('review.html').read_text(encoding='utf8')
    out.write_text(template.replace('__LAB_DATA__', payload), encoding='utf8')
    if publish:
        publish.mkdir(parents=True,exist_ok=True)
        content = payload.encode('utf8')
        fingerprint = hashlib.sha256(content).hexdigest()
        bundle = publish/(fingerprint+'.json')
        if not bundle.exists():
            bundle.write_bytes(content)
        if bundle.read_bytes()!=content:
            raise ValueError('Existing review bundle is corrupt')
        pointer = publish/(fingerprint+'.tmp')
        pointer.write_text(fingerprint,encoding='ascii')
        pointer.replace(publish/'current')
        print('Urban Lab snapshot', fingerprint)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lab', type=Path, required=True)
    parser.add_argument('--preview', type=Path, required=True)
    parser.add_argument('--video', type=Path)
    parser.add_argument('--stress', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--publish', type=Path, help='Local directory read by the authenticated viewer')
    parser.add_argument('--stream', type=Path)
    args = parser.parse_args()
    compile_page(args.lab, args.preview, args.out, args.video, args.stress, args.publish, args.stream)
