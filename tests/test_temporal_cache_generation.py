"""Standard-library QA; all generated predictions are isolated fake fixtures."""
from contextlib import redirect_stdout, redirect_stderr
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from tools import generate_temporal_cache as cache
from tools.forecasting.cache_paths import cache_directories


def token(i):
    return f'{i:032x}'


def temporary_directory():
    # Keep fixture paths below Windows MAX_PATH, even in a long host temp root.
    parent = cache.ROOT / '.cache/temporal-tests'
    parent.mkdir(parents=True, exist_ok=True)
    return TemporaryDirectory(dir=parent)


def snapshot(root):
    protocol = dict(name='test-protocol')
    fp = cache.digest(protocol)
    baseline = dict(shared_fingerprint='test-baseline')
    frames, inventory = [], []
    for i in range(4):
        frame = dict(sample_token=token(i), scene='train-scene', frame_index=i,
            timestamp_us=(i + 1) * 100, lidar_sample_data_token=token(i + 10),
            lidar_filename=f'samples/LIDAR_TOP/{i}.bin', action='plan_new_verified_cache',
            latest_used_timestamp_us=(i + 1) * 100, required_by_potential_windows=[])
        frames.append(frame)
        inventory.append(dict(frame, split='mini_train', adapter_valid=True,
                              reference_timestamp_us=frame['timestamp_us']))
    windows = []
    for i in (2, 3):
        history = [dict(sample_token=f['sample_token'], scene=f['scene'], frame_index=f['frame_index'],
                        reference_timestamp_us=f['timestamp_us']) for f in frames[i-2:i+1]]
        windows.append(dict(window_id=token(i), anchor_token=token(i), scene='train-scene',
            anchor_timestamp_us=(i+1)*100, input_cutoff_us=(i+1)*100, history=history,
            future=[dict(scene='train-scene', target_gt=dict(status='valid_gt')) for _ in range(3)],
            potential_after_verified_cache_generation=True, potential_blockers=[]))
        for f in frames[i-2:i+1]:
            f['required_by_potential_windows'].append(token(i))
    train = dict(split='mini_train', purpose='training', official_scenes=['train-scene'],
                 protocol_fingerprint=fp, potential_windows_after_cache=2, windows=windows)
    val = dict(split='mini_val', purpose='evaluation_only_not_training', official_scenes=['val-scene'],
               protocol_fingerprint=fp)
    report = dict(kind='temporal_training_readiness_v1', audit_complete=True, protocol_fingerprint=fp,
                  cache_plan_summary=dict(baseline_identity=baseline),
                  splits=dict(mini_train=dict(potential_windows_after_cache=2)))
    plan = dict(split='mini_train', baseline_identity=baseline, frames=frames,
                minimum_missing_frames_for_potential_windows=4)
    values = [report, plan, train, val, dict(frames=inventory), protocol]
    for name, value in zip(cache.SNAPSHOT_FILES, values):
        cache.write_json(root / name, value)


def change(root, name, mutate):
    value = cache.read_json(root / name)
    mutate(value)
    cache.write_json(root / name, value, replace=True)


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.temp = temporary_directory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        snapshot(self.root)

    def test_pilot_is_one_complete_window_and_minimum_is_unique_union(self):
        pilot = cache.load_selection(self.root, 'pilot')
        minimum = cache.load_selection(self.root, 'minimum')
        self.assertEqual([f['sample_token'] for f in pilot['frames']], [token(i) for i in range(3)])
        self.assertEqual(pilot['potential_window_ids'], [token(2)])
        self.assertEqual(minimum['expected_frames'], 4)
        self.assertEqual(minimum['potential_window_ids'], [token(2), token(3)])
        self.assertFalse(minimum['temporal_input_contract']['future_gt_is_input'])

    def test_history_may_be_after_its_own_lidar_but_never_after_anchor(self):
        change(self.root, 'cache_generation_plan.json', lambda d: d['frames'][0].update(latest_used_timestamp_us=101))
        self.assertEqual(cache.load_selection(self.root, 'pilot')['expected_frames'], 3)
        change(self.root, 'cache_generation_plan.json', lambda d: d['frames'][0].update(latest_used_timestamp_us=301))
        with self.assertRaisesRegex(ValueError, 'Noncausal'):
            cache.load_selection(self.root, 'pilot')

    def test_validation_frame_cannot_enter_training(self):
        change(self.root, 'frame_inventory.json', lambda d: d['frames'][0].update(split='mini_val'))
        with self.assertRaisesRegex(ValueError, 'validation'):
            cache.load_selection(self.root, 'minimum')

    def test_overlapping_scene_sets_rejected(self):
        change(self.root, 'validation_manifest.json', lambda d: d.update(official_scenes=['train-scene']))
        with self.assertRaisesRegex(ValueError, 'overlap'):
            cache.load_selection(self.root, 'pilot')

    def test_duplicate_or_path_token_rejected(self):
        for bad in (token(1), '../outside'):
            with self.subTest(bad=bad):
                plan = cache.read_json(self.root / 'cache_generation_plan.json')
                corrupted = deepcopy(plan)
                corrupted['frames'][0]['sample_token'] = bad
                cache.write_json(self.root / 'cache_generation_plan.json', corrupted, replace=True)
                with self.assertRaises(ValueError):
                    cache.load_selection(self.root, 'pilot')
                cache.write_json(self.root / 'cache_generation_plan.json', plan, replace=True)

    def test_changed_protocol_rejected(self):
        change(self.root, 'protocol.json', lambda d: d.update(name='different'))
        with self.assertRaisesRegex(ValueError, 'fingerprint'):
            cache.load_selection(self.root, 'pilot')

    def test_missing_plan_membership_rejected(self):
        change(self.root, 'cache_generation_plan.json', lambda d: d['frames'][0].update(required_by_potential_windows=[]))
        with self.assertRaisesRegex(ValueError, 'membership'):
            cache.load_selection(self.root, 'pilot')

    def test_sensor_blocked_frame_rejected(self):
        change(self.root, 'cache_generation_plan.json', lambda d: d['frames'][0].update(action='blocked_sensor_input'))
        with self.assertRaisesRegex(ValueError, 'blocked sensor'):
            cache.load_selection(self.root, 'pilot')

    def test_future_gt_is_not_read_for_planning(self):
        # Planning never opens a GT path, even if a snapshot includes one.
        change(self.root, 'train_manifest.json', lambda d: d['windows'][0]['future'][0]['target_gt'].update(gt_path='/missing/gt.npy'))
        self.assertEqual(cache.load_selection(self.root, 'pilot')['expected_frames'], 3)

    def test_atomic_immutable_write_preserves_existing_record(self):
        old = (self.root / 'protocol.json').read_bytes()
        with self.assertRaises(FileExistsError):
            cache.write_json(self.root / 'protocol.json', dict(fake=True))
        self.assertEqual((self.root / 'protocol.json').read_bytes(), old)
        self.assertFalse(list(self.root.glob('*.pending')))


class FrameExecutionTests(unittest.TestCase):
    def setUp(self):
        self.temp = temporary_directory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.readiness = self.root / 'readiness'
        snapshot(self.readiness)
        self.selection = cache.load_selection(self.readiness, 'pilot')
        self.out = self.root / 'output'
        self.out.mkdir()
        self.context = dict(shared_fingerprint='test-baseline', cfg=None)
        samples = {f['sample_token']: dict(sample=dict(token=f['sample_token']), split='mini_train',
                    scene=dict(name=f['scene']), frame_index=f['frame_index'],
                    lidar=dict(token=f['lidar_sample_data_token'], timestamp=f['timestamp_us'], filename=f['lidar_filename']))
                   for f in self.selection['frames']}
        def validate(md, report):
            if md['dataset']['split'] != report['split'] or report['split'] != 'mini_train':
                raise ValueError('Split mismatch')
        self.catalog = SimpleNamespace(samples=samples, nusc=None, validate_sample=Mock(side_effect=validate),
            splits=dict(mini_train=['train-scene'], mini_val=['val-scene']))
        self.context['catalog'] = self.catalog
        def audit(md):
            i = int(md['sample_token'], 16)
            return [dict(timestamp_us=(i+1)*100, ego_pose_timestamp_us=(i+1)*100, used_in_prediction=True)]
        self.context['sensor_auditor'] = SimpleNamespace(_sensor_audit=Mock(side_effect=audit))
        self.backend = SimpleNamespace(ARTIFACTS=['metadata.json', 'report.json', 'occupancy.npz'])
        self.backend.inference = SimpleNamespace(make_frame_info=Mock(side_effect=lambda n,s,c,w: (None, None, dict(sample_token=s['token']))))
        self.backend.sensor_identity = Mock(side_effect=lambda base,shared: ('input-'+base['sample_token'], {}))
        self.backend.completed_candidates = lambda parent: sorted(p for p in parent.glob('*') if p.is_dir() and not p.name.endswith('.pending'))
        self.backend.file_records = lambda folder,names: {n:cache.file_record(folder/n) for n in names}
        self.backend.pending_attempt = self.pending
        self.backend.publish = self.publish
        self.backend.prediction_cache = Mock(side_effect=self.load_committed)
        self.backend.evaluator = SimpleNamespace(load_prediction=self.load_prediction)
        self.session = SimpleNamespace(predict=Mock(side_effect=self.predict), close=Mock())
        self.factory = Mock(return_value=self.session)

    @staticmethod
    def pending(parent):
        path = parent / 'attempt.pending'
        path.mkdir(parents=True)
        return path

    @staticmethod
    def publish(path):
        final = path.with_name('completed')
        path.rename(final)
        return final

    @staticmethod
    def load_prediction(path):
        return cache.read_json(path/'metadata.json'), cache.read_json(path/'report.json'), None, {}

    def load_committed(self, folder, entry, context, input_fp):
        receipt = cache.read_json(folder / 'prediction_commit.json')
        actual = self.backend.file_records(folder, [*self.backend.ARTIFACTS, 'resolved_config.py'])
        if receipt['artifact_hashes'] != actual or receipt['input_fingerprint'] != input_fp:
            return None, 'fixture hash/input mismatch'
        return dict(folder=folder, metadata=cache.read_json(folder/'metadata.json'), hashes=actual), None

    @staticmethod
    def predict(item, base, inputs, sweeps, input_fp, sensors, folder, report):
        md = dict(sample_token=item['sample']['token'], dataset=dict(split='mini_val'))
        report.update(status='success', split='mini_val')
        cache.write_json(folder/'metadata.json', md)
        cache.write_json(folder/'report.json', report)
        (folder/'occupancy.npz').write_bytes(b'isolated fake fixture; not a real prediction')
        (folder/'resolved_config.py').write_text('# fixture', encoding='utf-8')

    def run_frames(self, **kwargs):
        with redirect_stdout(StringIO()):
            return cache.run_frames(self.selection, self.out, self.context, self.backend,
                                    session_factory=self.factory, **kwargs)

    def test_one_model_load_three_verified_predictions_and_no_training_claim(self):
        result = self.run_frames()
        self.factory.assert_called_once()
        self.assertEqual(self.session.predict.call_count, 3)
        self.session.close.assert_called_once()
        self.assertEqual(result['status'], 'cache_complete')
        self.assertEqual(result['verified_history_window_ids'], [token(2)])
        self.assertFalse(result['training_ready'])
        self.assertEqual(self.catalog.validate_sample.call_count, 3)

    def test_resume_reuses_commits_without_loading_model(self):
        self.run_frames()
        self.factory.reset_mock()
        result = self.run_frames()
        self.factory.assert_not_called()
        self.assertEqual(result['reused_predictions'], 3)
        self.assertEqual(len(list((self.out/'sessions').glob('*.json'))), 2)

    def test_verify_only_missing_cache_never_loads_model(self):
        result = self.run_frames(verify_only=True)
        self.factory.assert_not_called()
        self.assertEqual(result['status'], 'cache_partial')
        self.assertEqual(result['verified_history_window_ids'], [])

    def test_tampered_committed_artifact_fails_without_regeneration(self):
        self.run_frames()
        next((self.out/'frames').rglob('occupancy.npz')).write_bytes(b'tampered')
        self.factory.reset_mock()
        with self.assertRaisesRegex(ValueError, 'committed cache is invalid'):
            self.run_frames()
        self.factory.assert_not_called()
        self.assertEqual(cache.read_json(self.out/'progress.json')['status'], 'failed_or_interrupted')

    def test_raw_sensor_change_during_forward_prevents_publication(self):
        self.backend.sensor_identity.side_effect = [('before', {}), ('after', {})]
        with self.assertRaisesRegex(ValueError, 'changed during prediction'):
            self.run_frames()
        self.assertFalse(list(self.out.rglob('prediction_commit.json')))
        self.assertEqual(len(list(self.out.rglob('*.pending'))), 1)
        self.session.close.assert_called_once()

    def test_exporter_annotations_do_not_mutate_fingerprinted_input_base(self):
        predict = self.session.predict.side_effect
        def annotate(item, base, *args):
            base['postprocessing_annotation'] = 'must not enter the raw input identity'
            return predict(item, base, *args)
        self.session.predict.side_effect = annotate
        self.backend.sensor_identity.side_effect = lambda base, shared: (cache.digest(base), {})
        self.assertEqual(self.run_frames()['status'], 'cache_complete')

    def test_failed_forward_stops_without_processing_more_frames(self):
        self.session.predict.side_effect = RuntimeError('fixture OOM')
        with self.assertRaisesRegex(RuntimeError, 'OOM'):
            self.run_frames()
        self.assertEqual(self.session.predict.call_count, 1)
        self.assertFalse(list(self.out.rglob('prediction_commit.json')))
        self.session.close.assert_called_once()

    def test_failed_initialization_does_not_retry(self):
        self.factory.side_effect = RuntimeError('no CUDA')
        with self.assertRaisesRegex(RuntimeError, 'no CUDA'):
            self.run_frames()
        self.factory.assert_called_once()

    def test_incompatible_sdk_split_or_frame_is_rejected(self):
        cache.check_catalog(self.selection, self.catalog)
        self.catalog.samples[token(0)]['split'] = 'mini_val'
        with self.assertRaisesRegex(ValueError, 'official nuScenes'):
            cache.check_catalog(self.selection, self.catalog)

    def test_runtime_baseline_mismatch_fails_before_model_or_numpy_import(self):
        self.backend.prepare_context = Mock(return_value=dict(shared_fingerprint='wrong-baseline'))
        args = SimpleNamespace(config='baseline.py', data_root=None, checkpoint=None, out_dir=self.out)
        with self.assertRaisesRegex(ValueError, 'Runtime differs'):
            cache.prepare_runtime(args, self.selection, self.backend)
        self.factory.assert_not_called()

    def test_windows_execution_is_blocked_before_output_creation(self):
        out = self.out/'fresh'
        with patch.object(cache, 'validate_output', return_value=out), patch.object(cache.sys, 'platform', 'win32'), redirect_stderr(StringIO()):
            result = cache.main(['--execute', '--readiness-root', str(self.readiness), '--out-dir', str(out)])
        self.assertEqual(result, 1)
        self.assertFalse(out.exists())

    def test_plan_cli_refuses_to_overwrite_and_preserves_selection(self):
        out = self.out/'fresh'
        argv = ['--plan-only', '--readiness-root', str(self.readiness), '--out-dir', str(out)]
        with patch.object(cache, 'validate_output', return_value=out), redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            self.assertEqual(cache.main(argv), 0)
            original = (out/'selection.json').read_bytes()
            self.assertEqual(cache.main(argv), 1)
            self.assertEqual((out/'selection.json').read_bytes(), original)

    def test_partial_resume_keeps_verified_cache_and_retries_only_missing_frames(self):
        predict = self.session.predict.side_effect
        count = 0
        def fail_second(*args):
            nonlocal count
            count += 1
            if count == 2:
                raise RuntimeError('interrupted fixture')
            return predict(*args)
        self.session.predict.side_effect = fail_second
        with self.assertRaisesRegex(RuntimeError, 'interrupted'):
            self.run_frames()
        self.session.predict.side_effect = predict
        # Real backend creates UUID attempts. Give this fixture a distinct retry.
        def retry(parent):
            path = parent/'retry.pending'
            path.mkdir(parents=True)
            return path
        self.backend.pending_attempt = retry
        result = self.run_frames()
        self.assertEqual(result['reused_predictions'], 1)
        self.assertEqual(result['new_predictions'], 2)
        self.assertEqual(result['status'], 'cache_complete')

    def test_export_split_is_corrected_before_hash_commit(self):
        self.run_frames()
        folder = self.out/'frames'/token(0)/'completed'
        self.assertEqual(cache.read_json(folder/'metadata.json')['dataset']['split'], 'mini_train')
        self.assertEqual(cache.read_json(folder/'report.json')['split'], 'mini_train')
        self.assertEqual(cache.read_json(folder/'prediction_commit.json')['artifact_hashes'],
                         self.backend.file_records(folder, [*self.backend.ARTIFACTS, 'resolved_config.py']))

    def test_updated_manifest_cannot_expand_verified_window_claim(self):
        change(self.readiness, 'train_manifest.json', lambda d: d['windows'][0].update(input_cutoff_us=999))
        with self.assertRaisesRegex(ValueError, 'manifest changed'):
            self.run_frames()


class RealSnapshotTests(unittest.TestCase):
    def test_current_snapshot_selection_and_planning_need_no_numpy_or_model(self):
        root = cache.ROOT/'work/forecasting/training_readiness_v1'
        if not root.is_dir():
            self.skipTest('Local historical readiness snapshot is not distributed with source')
        code = """
import importlib.abc, sys
class Guard(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'numpy','torch','occfusion','mmengine','mmdet3d','nuscenes'}:
            raise RuntimeError('Forbidden planner import: '+fullname)
sys.meta_path.insert(0,Guard())
from tools.generate_temporal_cache import load_selection
from pathlib import Path
pilot=load_selection(Path(sys.argv[1]),'pilot')
full=load_selection(Path(sys.argv[1]),'minimum')
assert pilot['expected_frames']==3
assert [f['frame_index'] for f in pilot['frames']]==[14,15,16]
assert full['expected_frames']==186
assert len(full['potential_window_ids'])==147
"""
        result = subprocess.run([sys.executable, '-B', '-c', code, str(root)], cwd=cache.ROOT,
                                text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_output_must_not_overlap_old_forecasting_results(self):
        with self.assertRaisesRegex(ValueError, 'under work/forecasting'):
            cache.validate_output(cache.ROOT/'work_dirs/new', cache.ROOT/'work/forecasting/readiness')
        with self.assertRaisesRegex(ValueError, 'overlaps readiness'):
            cache.validate_output(cache.ROOT/'work/forecasting/readiness/new', cache.ROOT/'work/forecasting/readiness')


class CacheDiscoveryTests(unittest.TestCase):
    def test_extra_roots_deduplicate_and_ignore_unpublished_or_hidden_bundles(self):
        with temporary_directory() as temp:
            root = Path(temp)
            for relative in ('base/one', 'new/two', 'new/failure.pending', 'new/.hidden'):
                folder = root/relative
                folder.mkdir(parents=True)
                (folder/'occupancy.npz').write_bytes(b'fixture')
            actual = cache_directories([root/'base', root/'new', root/'new', root])
            self.assertEqual(actual, sorted([(root/'base/one').resolve(), (root/'new/two').resolve()]))

    def test_staging_root_cannot_be_promoted_to_a_published_cache(self):
        with self.assertRaisesRegex(ValueError, 'unpublished'):
            cache_directories([Path('fake.pending')])


if __name__ == '__main__':
    unittest.main()
