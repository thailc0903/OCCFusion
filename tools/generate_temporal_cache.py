#!/usr/bin/env python3
"""Create mini_train occupancy history caches without GT or web queue access.

Planning uses only the Python standard library. Execution requires the original
Linux/WSL model environment and an unchanged, fingerprint-matching baseline.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
KIND = 'occfusion_temporal_train_cache_v1'
SNAPSHOT_FILES = ('readiness_report.json', 'cache_generation_plan.json',
                  'train_manifest.json', 'validation_manifest.json',
                  'frame_inventory.json', 'protocol.json')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def file_record(path):
    sha = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            sha.update(block)
    return dict(sha256=sha.hexdigest(), bytes=Path(path).stat().st_size)


def read_json(path):
    def reject(value):
        raise ValueError('Non-finite JSON value: ' + value)
    value = json.loads(Path(path).read_bytes(), parse_constant=reject)
    require(isinstance(value, dict), 'Expected JSON object')
    return value


def write_json(path, value, *, replace=False):
    """Atomic publish; immutable records never overwrite an existing file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.pending')
    try:
        with temporary.open('x', encoding='utf-8') as stream:
            stream.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
            stream.flush()
            os.fsync(stream.fileno())
        if replace:
            os.replace(temporary, path)
        elif sys.platform == 'win32':
            # Windows rename is exclusive; hardlinks can be unavailable in a
            # restricted Windows host. POSIX rename would overwrite a target.
            os.rename(temporary, path)
        else:
            os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def unique_by_token(frames):
    result = {}
    for frame in frames:
        token = frame['sample_token']
        require(bool(re.fullmatch('[0-9a-f]{32}', token)), 'Invalid sample token')
        require(token not in result, 'Duplicate sample token')
        result[token] = frame
    return result


def load_selection(readiness_root, selection):
    """Cross-check the saved plan against scene splits, windows and inventory."""
    root = Path(readiness_root).resolve()
    before = {name: file_record(root / name) for name in SNAPSHOT_FILES}
    data = {name: read_json(root / name) for name in SNAPSHOT_FILES}
    require(before == {n: file_record(root / n) for n in SNAPSHOT_FILES},
            'Readiness snapshot changed while reading')
    report, plan, train, val, inventory, protocol = [data[n] for n in SNAPSHOT_FILES]
    require(selection in ('pilot', 'minimum'), 'Unknown selection')
    require(report['audit_complete'] and report['kind'] == 'temporal_training_readiness_v1',
            'Need a completed temporal readiness audit')
    require(plan['split'] == train['split'] == 'mini_train' and train['purpose'] == 'training',
            'Training input must be official mini_train')
    require(val['split'] == 'mini_val' and val['purpose'] == 'evaluation_only_not_training',
            'Validation must remain evaluation only')
    require(not set(train['official_scenes']) & set(val['official_scenes']), 'Train/val overlap')
    require(digest(protocol) == report['protocol_fingerprint'] == train['protocol_fingerprint']
            == val['protocol_fingerprint'], 'Protocol fingerprint mismatch')
    require(plan['baseline_identity'] == report['cache_plan_summary']['baseline_identity'],
            'Plan baseline identity mismatch')
    frames = unique_by_token(plan['frames'])
    inventory = unique_by_token(inventory['frames'])
    required = defaultdict(list)
    potential = []
    for window in sorted(train['windows'], key=lambda w: (w['scene'], w['anchor_timestamp_us'], w['window_id'])):
        require(window['scene'] in train['official_scenes'], 'Window outside mini_train')
        if not window['potential_after_verified_cache_generation']:
            continue
        require(not window['potential_blockers'] and len(window['history']) == 3,
                'Malformed potential window')
        require(window['input_cutoff_us'] == window['anchor_timestamp_us'], 'Changed input cutoff')
        require(len(window['future']) == 3 and all(window['future']), 'Missing future targets')
        for target in window['future']:
            require(target['scene'] == window['scene'] and target['target_gt']['status'] == 'valid_gt',
                    'Future target crosses scene or has invalid GT')
        for history in window['history']:
            require(history is not None and history['scene'] == window['scene'], 'History crosses scene')
            token = history['sample_token']
            require(token in frames, 'Plan is missing a required history frame')
            frame = frames[token]
            require(frame['latest_used_timestamp_us'] <= window['input_cutoff_us'], 'Noncausal history input')
            require(frame['timestamp_us'] == history['reference_timestamp_us']
                    and frame['frame_index'] == history['frame_index'], 'History identity mismatch')
            required[token].append(window['window_id'])
        require(window['history'][-1]['sample_token'] == window['anchor_token'], 'Wrong history anchor')
        potential.append(window)
    require(bool(potential), 'No potential training windows')
    require(len(potential) == train['potential_windows_after_cache']
            == report['splits']['mini_train']['potential_windows_after_cache'], 'Window count mismatch')
    for token, frame in frames.items():
        actual = inventory[token]
        require(actual['split'] == 'mini_train' and frame['scene'] in train['official_scenes'],
                'Plan includes a validation or unknown scene')
        require(all(frame[k] == actual[k] for k in ('scene', 'frame_index', 'lidar_sample_data_token', 'lidar_filename'))
                and frame['timestamp_us'] == actual['reference_timestamp_us'], 'Frame inventory mismatch')
        require(sorted(frame['required_by_potential_windows']) == sorted(required.get(token, [])),
                'Required window membership mismatch')
        if required.get(token):
            require(frame['action'] == 'plan_new_verified_cache' and actual['adapter_valid'],
                    'Required frame has blocked sensor input')
    require(len(required) == plan['minimum_missing_frames_for_potential_windows'], 'Minimum cache count mismatch')
    chosen = set(required) if selection == 'minimum' else {h['sample_token'] for h in potential[0]['history']}
    selected = sorted((deepcopy(frames[t]) for t in chosen), key=lambda f: (f['scene'], f['frame_index'], f['sample_token']))
    windows = [w['window_id'] for w in potential if {h['sample_token'] for h in w['history']} <= chosen]
    return dict(kind=KIND, schema_version=1, split='mini_train', selection=selection,
                readiness_root=str(root), readiness_files=before,
                protocol_fingerprint=report['protocol_fingerprint'], baseline_identity=plan['baseline_identity'],
                official_scene_names=train['official_scenes'], validation_scene_names=val['official_scenes'],
                expected_frames=len(selected), potential_window_ids=windows, frames=selected,
                temporal_input_contract=dict(history_count=3, labels='XYZ uint8, 0..16; unknown only under an invalid mask',
                    confidence='max_softmax_probability; uncalibrated, not full class probabilities',
                    alignment='full SE(3), anchor native LIDAR_TOP; separate history valid masks',
                    horizons_us=[500000, 1000000, 1500000], backbone='frozen OCCFusion C+L+R',
                    proposed_head='small temporal occupancy head using aligned labels/confidence; no flow supervision',
                    logits_or_features=False, future_gt_is_input=False),
                provenance_limit='Checkpoint pretraining sample independence is unverified; mini splits are prototype scopes.')


@contextmanager
def exclusive_lock(path):
    """Same OS flock mechanism as the web worker; fail immediately if busy."""
    import fcntl
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError('GPU/output lane is busy: ' + str(path)) from error
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def validate_output(out, readiness_root):
    out, readiness = Path(out).resolve(), Path(readiness_root).resolve()
    parent = (ROOT / 'work/forecasting').resolve()
    require(out.is_relative_to(parent) and out != parent, 'Output must be under work/forecasting')
    require(not out.is_relative_to(readiness) and not readiness.is_relative_to(out), 'Output overlaps readiness snapshot')
    require(not any((p / 'protocol.json').exists() for p in [out, *out.parents] if p.is_relative_to(parent)),
            'Output overlaps an existing forecasting artifact')
    return out


def check_catalog(selection, catalog):
    require(set(selection['official_scene_names']) == set(catalog.splits['mini_train'])
            and set(selection['validation_scene_names']) == set(catalog.splits['mini_val']), 'Official SDK split changed')
    for frame in selection['frames']:
        item = catalog.samples[frame['sample_token']]
        require(item['split'] == 'mini_train' and item['scene']['name'] == frame['scene']
                and item['frame_index'] == frame['frame_index'] and item['lidar']['token'] == frame['lidar_sample_data_token']
                and item['lidar']['timestamp'] == frame['timestamp_us']
                and item['lidar']['filename'] == frame['lidar_filename'], 'Selected frame differs from official nuScenes metadata')


def correct_split(folder):
    """The reused benchmark exporter declares mini_val; relabel before commit.

    This changes only split declarations. Model, sensor input metadata and input
    fingerprint stay byte-equivalent to the verified inference path.
    """
    metadata, report = read_json(folder / 'metadata.json'), read_json(folder / 'report.json')
    require(metadata['dataset']['split'] == report['split'] == 'mini_val', 'Unexpected baseline exporter split')
    metadata['dataset']['split'] = report['split'] = 'mini_train'
    write_json(folder / 'metadata.json', metadata, replace=True)
    write_json(folder / 'report.json', report, replace=True)


def run_frames(selection, out, context, backend, *, verify_only=False, session_factory=None):
    """One model load, fail fast, immutable attempts; fixture-injectable for CPU QA."""
    session = None
    session_factory = session_factory or backend.BaselineSession
    progress = dict(kind=KIND, session_id=uuid.uuid4().hex, selection_sha256=digest(selection), status='running', frames={},
                    started_at_utc=datetime.now(timezone.utc).isoformat(), new_predictions=0,
                    reused_predictions=0, model_initialization_attempts=0, verified_only=verify_only)
    validated = {}
    try:
        for frame in selection['frames']:
            token = frame['sample_token']
            state = dict(status='running')
            progress['frames'][token] = state
            try:
                item = context['catalog'].samples[token]
                warnings = []
                inputs, sweeps, base = backend.inference.make_frame_info(context['catalog'].nusc, item['sample'], context['cfg'], warnings)
                input_fp, sensors = backend.sensor_identity(base, context['shared_fingerprint'])
                parent = out / 'frames' / token
                require(parent.resolve().is_relative_to(out.resolve()), 'Frame path escapes output')
                candidates = backend.completed_candidates(parent)
                prediction = None
                for folder in candidates:
                    require(folder.resolve().is_relative_to(parent.resolve()), 'Cache directory escapes output')
                    prediction, reason = backend.prediction_cache(folder, frame, context, input_fp)
                    require(prediction is not None, 'Existing committed cache is invalid; preserve it and use a fresh output: ' + str(reason))
                    if prediction:
                        break
                if prediction:
                    progress['reused_predictions'] += 1
                else:
                    if verify_only:
                        state.update(status='missing_cache')
                        continue
                    if session is None:
                        progress['model_initialization_attempts'] += 1
                        session = session_factory(context, 1)
                    folder = backend.pending_attempt(parent)
                    state['pending_dir'] = str(folder)
                    report = dict(status='started', warnings=warnings)
                    # The legacy exporter adds point_counts to metadata.sensors
                    # through a shallow copy. Keep the fingerprinted input base
                    # independent of those postprocessing annotations.
                    session.predict(item, deepcopy(base), inputs, sweeps, input_fp, sensors, folder, report)
                    require(report['status'] == 'success', 'Prediction did not finish successfully')
                    correct_split(folder)
                    # Rehash every raw sensor after forward to catch changes during inference.
                    after_fp, after_sensors = backend.sensor_identity(base, context['shared_fingerprint'])
                    require(after_fp == input_fp and after_sensors == sensors, 'Raw sensor bytes changed during prediction')
                    # Validate tensor schema, official split and sensor provenance BEFORE publication.
                    metadata, saved_report, _, _ = backend.evaluator.load_prediction(folder)
                    context['catalog'].validate_sample(metadata, saved_report)
                    context['sensor_auditor']._sensor_audit(metadata)
                    write_json(folder / 'prediction_commit.json', dict(status='success', sample_token=token,
                        input_fingerprint=input_fp, shared_fingerprint=context['shared_fingerprint'],
                        artifact_hashes=backend.file_records(folder, [*backend.ARTIFACTS, 'resolved_config.py']),
                        cache_generator=dict(selection_sha256=digest(selection), script=file_record(Path(__file__)),
                                             split_correction='mini_val exporter declarations -> official mini_train')))
                    folder = backend.publish(folder)
                    prediction, reason = backend.prediction_cache(folder, frame, context, input_fp)
                    require(prediction is not None, 'Published cache validation failed: ' + str(reason))
                    progress['new_predictions'] += 1
                metadata = prediction['metadata']
                audited = context['sensor_auditor']._sensor_audit(metadata)
                latest = max(max(r['timestamp_us'], r['ego_pose_timestamp_us']) for r in audited if r['used_in_prediction'])
                state.update(status='success', prediction_dir=str(prediction['folder']),
                             prediction_sha256=prediction['hashes']['occupancy.npz']['sha256'],
                             latest_used_timestamp_us=latest)
                validated[token] = dict(state)
                print(f"{frame['scene']}/{frame['frame_index']}: verified", flush=True)
            except BaseException as error:
                state.update(status='failed', error=f'{type(error).__name__}: {error}')
                raise
            finally:
                write_json(out / 'progress.json', progress, replace=True)
        progress['status'] = 'cache_complete' if len(validated) == len(selection['frames']) else 'cache_partial'
        progress['verified_history_window_ids'] = verified_history_windows(selection, validated)
        progress['training_ready'] = False
        progress['training_ready_note'] = 'Cache verification only. Re-audit GT, build tensor dataset and training validation before training.'
        return progress
    except BaseException:
        progress['status'] = 'failed_or_interrupted'
        raise
    finally:
        try:
            if session is not None:
                session.close()
        finally:
            progress['finished_at_utc'] = datetime.now(timezone.utc).isoformat()
            write_json(out / 'progress.json', progress, replace=True)
            write_json(out / 'sessions' / (progress['session_id'] + '.json'), progress)


def verified_history_windows(selection, validated):
    """Report only current verified caches; never count potential as ready."""
    train = read_json(Path(selection['readiness_root']) / 'train_manifest.json')
    require(file_record(Path(selection['readiness_root']) / 'train_manifest.json')
            == selection['readiness_files']['train_manifest.json'], 'Train manifest changed during generation')
    result = []
    for window in train['windows']:
        if window['window_id'] not in selection['potential_window_ids']:
            continue
        if all(h['sample_token'] in validated and
               validated[h['sample_token']]['latest_used_timestamp_us'] <= window['input_cutoff_us']
               for h in window['history']):
            result.append(window['window_id'])
    return sorted(result)


def prepare_runtime(args, selection, backend):
    # GroundTruthIndex sees an absent path: no GT file enumeration/read/evaluation.
    context_args = argparse.Namespace(config=args.config, data_root=args.data_root,
        checkpoint=args.checkpoint, device='cuda:0', gt_root=str(args.out_dir / '_no_gt_inputs'))
    require(not Path(context_args.gt_root).exists(), 'GT placeholder must remain absent')
    context = backend.prepare_context(context_args)
    require(context['shared_fingerprint'] == selection['baseline_identity']['shared_fingerprint'],
            'Runtime differs from pinned baseline; do not relabel or weaken provenance. Use the original WSL environment.')
    check_catalog(selection, context['catalog'])
    from tools.forecasting.dataset import SequenceDataset
    auditor = SequenceDataset.__new__(SequenceDataset)
    auditor.catalog, auditor.shared_fingerprint = context['catalog'], context['shared_fingerprint']
    auditor.file_hash_cache = {}
    context['sensor_auditor'] = auditor
    return context


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--readiness-root', type=Path, default=ROOT / 'work/forecasting/training_readiness_v1')
    parser.add_argument('--selection', choices=('pilot', 'minimum'), default='pilot')
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--config', default='configs/OccFusion_infer_mini.py')
    parser.add_argument('--data-root')
    parser.add_argument('--checkpoint')
    parser.add_argument('--gpu-lock', type=Path, default=Path(os.environ.get('VIEWER_GPU_LOCK', ROOT / 'work/inference-worker/gpu.lock')))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--plan-only', action='store_true')
    mode.add_argument('--execute', action='store_true')
    mode.add_argument('--verify-only', action='store_true')
    parser.add_argument('--resume', action='store_true')
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    try:
        out = args.out_dir = validate_output(args.out_dir, args.readiness_root)
        selection = load_selection(args.readiness_root, args.selection)
        # Avoid changing an output at all on incompatible resume or an unavailable platform.
        manifest = out / 'selection.json'
        if args.resume:
            require(manifest.is_file() and read_json(manifest) == selection, 'Resume selection/provenance changed')
        else:
            require(not out.exists() or not any(out.iterdir()), 'Choose a fresh output or use --resume')
        if args.plan_only:
            require(not args.resume, 'Planning requires a fresh output')
            write_json(manifest, selection)
            print(json.dumps(dict(status='planned', frames=selection['expected_frames'],
                potential_windows=len(selection['potential_window_ids']), output=str(manifest))))
            return 0
        require(sys.platform == 'linux', 'Execution/verification requires the original Linux/WSL environment')
        from tools import benchmark_occupancy as backend
        with exclusive_lock(args.gpu_lock):
            with exclusive_lock(out / '.cache.lock'):
                if args.resume:
                    require(read_json(manifest) == selection, 'Resume manifest changed before lock acquisition')
                if not args.resume:
                    # Only the lock created by this invocation may already be present.
                    require(set(p.name for p in out.iterdir()) == {'.cache.lock'}, 'Output changed before lock acquisition')
                    write_json(manifest, selection)
                context = prepare_runtime(args, selection, backend)
                result = run_frames(selection, out, context, backend, verify_only=args.verify_only)
                print(json.dumps(dict(status=result['status'], frames_verified=sum(s['status'] == 'success' for s in result['frames'].values()),
                    history_windows_verified=len(result['verified_history_window_ids']), training_ready=False)))
                return 0 if result['status'] == 'cache_complete' else 2
    except Exception as error:
        print(f'Temporal cache blocked: {type(error).__name__}: {error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
