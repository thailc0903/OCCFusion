"""Unit tests for Pipeline v2 (2025-2026) modules: Phases 1v2 through 5.

Stdlib-only tests run on both Windows Python 3.12 and WSL Python;
NumPy-dependent tests run automatically in the WSL rav25 environment.
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import numpy as np
except ImportError:  # pragma: no cover - Windows host without numpy
    np = None


class Phase4HardCaseMinerTests(unittest.TestCase):
    """Stdlib-only tests for Phase 4 hard-case scoring, taxonomy & ODD scenario cards."""

    def test_hard_case_scoring_and_regression_card_generation(self):
        from tools.mining.hard_case_miner import (
            build_regression_scenario_cards,
            score_hard_case_window,
        )

        win_rec = dict(
            scene_name='scene-0103',
            anchor_frame_index=12,
            anchor_sample_token='tok_demo_123',
            physics_guard=dict(
                composite_physics_violation_score=0.52,
                alg_3a_ray_casting=dict(violation_rate=0.03),
                alg_3b_ground_floating=dict(floating_violation_voxels=4),
                alg_3c_cross_modal=dict(det_without_occ_count=1, occ_without_det_ratio=0.25),
                alg_3e_extrinsic_drift=dict(drift_detected=True),
            ),
            uncertainty=dict(p95_aleatoric_entropy=0.42, temporal_disagreement_rate=0.08),
            conformal_uq=dict(mean_conformal_set_size=2.4),
            occlusion_shadow=dict(max_shadow_risk=0.61),
            risk_field=dict(nominal_risk_level='HIGH_RISK', nominal_risk_score=0.82, nominal_min_ttc_s=0.5),
        )
        sc = score_hard_case_window(win_rec)
        self.assertGreater(sc['total_hard_case_score'], 0.5)
        self.assertIn('RAY_GHOST_CLUTTER', sc['odd_taxonomy_tags'])
        self.assertIn('EXTRINSIC_DRIFT_WARNING', sc['odd_taxonomy_tags'])
        self.assertIn('HIGH_COLLISION_CORRIDOR_RISK', sc['odd_taxonomy_tags'])

        cards = build_regression_scenario_cards([dict(
            scene_name='scene-0103',
            anchor_frame_index=12,
            anchor_sample_token='tok_demo_123',
            hard_case_scoring=sc,
        )])
        self.assertEqual(len(cards), 1)
        self.assertEqual(cards[0]['recommended_phase3_stress_scenario'], 'extrinsic_drift_2deg')
        self.assertTrue(cards[0]['acceptance_gate']['require_engineer_signoff'])

    def test_openai_vision_client_parses_mocked_json(self):
        from tools.mining.hard_case_miner import query_openai_vision_diagnosis

        fake_body = json.dumps({
            'choices': [{
                'message': {
                    'content': json.dumps({
                        'root_cause_hypothesis': 'Rain backscatter triggered false positive voxels',
                        'primary_sensor_failure_mode': 'lidar_attenuation',
                        'odd_environment_factors': ['heavy_rain'],
                        'recommended_stress_test_scenario': 'rain_s3',
                        'engineer_review_checklist': ['Check ray mask', 'Check radar fusion', 'Approve card'],
                    })
                }
            }],
            'usage': {'prompt_tokens': 100, 'completion_tokens': 50},
        }).encode('utf-8')

        class _FakeResp:
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False
            def read(self):
                return fake_body

        with mock.patch('urllib.request.urlopen', return_value=_FakeResp()):
            res = query_openai_vision_diagnosis({'scene_name': 'scene-0103'}, None, api_key='sk-test-fake')
        self.assertEqual(res['status'], 'vlm_diagnosed')
        self.assertEqual(res['review_status'], 'pending_engineer_review')
        self.assertEqual(res['diagnosis']['recommended_stress_test_scenario'], 'rain_s3')


@unittest.skipIf(np is None, 'NumPy required (run in WSL rav25 environment)')
class NumPyPipelineV2Tests(unittest.TestCase):
    """Full algorithmic unit tests for Phases 1v2, 2, 3, and 5."""

    def test_phase1v2_gaussian_splat_moves_dynamic_blob(self):
        from tools.forecasting.gaussian_splat import (
            extract_moving_gaussians,
            splat_gaussians_to_horizon,
        )

        occ = np.zeros((200, 200, 16), dtype=np.uint8)
        occ[100:104, 100:103, 5:8] = 4  # car
        prob = np.full((200, 200, 16), 0.9, dtype=np.float32)
        flow = np.zeros((2, 200, 200), dtype=np.float32)
        flow[0, 100:104, 100:103] = 4.0  # +4 m/s along +X -> +4 cells in 0.5s

        gs = extract_moving_gaussians(occ, prob, flow, min_speed_mps=1.5)
        self.assertEqual(len(gs), 1)
        logits = np.full((200, 200, 16, 17), -3.0, dtype=np.float32)
        logits[..., 0] = 0.0
        flow3d = np.zeros((200, 200, 16, 3), dtype=np.float32)
        splat_gaussians_to_horizon(gs, 0.5, logits, flow3d)
        # Shifted center around x=105..106 should have boosted class-4 logit
        self.assertGreater(float(logits[105, 101, 6, 4]), float(logits[105, 101, 6, 0]))

    def test_phase2_physics_conformal_and_risk(self):
        from tools.calibration.conformal_uq import (
            HierarchicalConformalCalibrator,
            compute_uncertainty_maps,
            fit_temperature_scaling,
        )
        from tools.risk.risk_field import (
            compute_occlusion_shadow_map,
            evaluate_counterfactual_trajectories,
        )
        from tools.verification.physics_guard import run_all_physics_checks

        occ = np.zeros((200, 200, 16), dtype=np.uint8)
        occ[:, :, 5] = 11  # driveable_surface
        occ[108:112, 100:104, 5:9] = 4  # car ahead at +4m..+6m along +X
        prob = np.full((200, 200, 16), 0.88, dtype=np.float32)
        flow = np.zeros((200, 200, 16, 3), dtype=np.float32)

        # Ray passing through (5, 0, -1.5) [z_idx=7] to a hit at (15, 0, -1.5) triggers Alg 3A ghost check
        lidar = np.array([[15.0, 0.0, -1.5], [16.0, 0.5, -1.5]], dtype=np.float32)
        phys = run_all_physics_checks(occ, flow, lidar_points_xyz=lidar)
        self.assertEqual(phys['alg_3a_ray_casting']['status'], 'checked')
        self.assertGreater(phys['alg_3a_ray_casting']['violation_voxels'], 0)

        # Temperature scaling & Conformal Prediction
        rng = np.random.default_rng(7)
        p_cal = rng.uniform(0.55, 0.95, size=2000)
        c_cal = (rng.random(2000) < 0.80).astype(np.float32)
        t_res = fit_temperature_scaling(p_cal, c_cal)
        self.assertGreater(t_res['fitted_temperature'], 0.0)

        conf = HierarchicalConformalCalibrator(alpha=0.10, temperature=t_res['fitted_temperature'])
        conf.fit(occ, prob, occ)
        c_eval = conf.predict_sets_and_verify(occ, prob, occ)
        self.assertGreaterEqual(c_eval['empirical_coverage_overall'], 0.90)

        uq = compute_uncertainty_maps(occ, prob, temperature=1.2)
        self.assertGreaterEqual(uq['mean_aleatoric_entropy'], 0.0)

        # Occlusion shadow & Counterfactual trajectories
        sh = compute_occlusion_shadow_map(occ)
        self.assertGreater(sh['high_risk_shadow_cells'], 0)
        horizons = np.stack([occ, occ, occ], axis=0)
        risk = evaluate_counterfactual_trajectories(
            horizons, ego_velocity_xy=(8.0, 0.0), shadow_risk_bev=sh['_shadow_risk_bev']
        )
        self.assertTrue(risk['analysis_only_no_vehicle_control'])
        self.assertIn(risk['nominal_risk_level'], ('SAFE', 'CAUTION', 'HIGH_RISK'))
        self.assertEqual(risk['nominal_min_ttc_s'], 0.5)

    def test_phase3_corruption_and_adaptive_ensemble(self):
        from tools.corruption.adverse_weather import (
            apply_synchronized_corruption,
            spatial_sensor_health_ensemble,
        )

        imgs = [np.full((64, 96, 3), 120, dtype=np.uint8) for _ in range(6)]
        lidar = np.random.default_rng(1).uniform(-20, 20, size=(300, 5)).astype(np.float32)
        radar = np.random.default_rng(2).uniform(-20, 20, size=(50, 5)).astype(np.float32)
        l2i = [np.eye(4, dtype=np.float64) for _ in range(6)]

        c_imgs, c_lid, c_rad, c_l2i, prov = apply_synchronized_corruption(
            imgs, lidar, radar, l2i, scenario='rain_s3', seed=42
        )
        self.assertEqual(prov['input_mode'], 'simulated_corruption')
        self.assertFalse(np.array_equal(c_imgs[0], imgs[0]))
        self.assertGreater(len(c_lid), 60)

        a_lbl = np.zeros((10, 10, 4), dtype=np.uint8)
        a_lbl[2, 2, 1] = 4
        b_lbl = np.zeros((10, 10, 4), dtype=np.uint8)
        b_lbl[2, 2, 1] = 4
        ens_l, ens_p = spatial_sensor_health_ensemble({
            'CLR': (a_lbl, np.full((10, 10, 4), 0.9, dtype=np.float32)),
            'CR': (b_lbl, np.full((10, 10, 4), 0.85, dtype=np.float32)),
        })
        self.assertEqual(int(ens_l[2, 2, 1]), 4)
        self.assertGreater(float(ens_p[2, 2, 1]), 0.8)

    def test_phase5_offline_rts_and_online_csr_cache(self):
        from tools.online_stream.fast_occfusion_runtime import (
            OnlineStreamingStateBank,
            install_cached_csr_view_transform,
        )
        from tools.video_offline.reconstruct_video_4d import (
            reconstruct_sequence_4d,
            rts_kalman_smooth_2d,
        )

        # RTS Kalman smoother reduces noise on linear motion
        t = np.arange(8, dtype=np.float64) * 0.5
        true_xy = np.stack([2.0 * t, 0.5 * t], axis=1)
        noisy = true_xy + np.random.default_rng(5).normal(0, 0.25, size=true_xy.shape)
        s_pos, s_vel = rts_kalman_smooth_2d(noisy, dt=0.5)
        self.assertEqual(s_pos.shape, (8, 2))
        self.assertEqual(s_vel.shape, (8, 2))

        # Offline sequence reconstructor
        f0 = np.full((90, 160, 3), 100, dtype=np.uint8)
        f1 = f0.copy()
        f1[45:70, 70:100] = 220
        out = reconstruct_sequence_4d([f0, f1, f0])
        self.assertEqual(out['occupancy_labels'].shape, (200, 200, 16))

        # Online CSR cache hit logic (mocked SingleScaleInverseMatrixVT)
        class SingleScaleInverseMatrixVT:
            def __init__(self):
                self.calls = 0
            def get_vt_matrix(self, img_feats, img_metas):
                self.calls += 1
                return ('vt_xyz', 'vt_xy', 'div_xyz', 'div_xy', 'valid_nc')

        class _DummyModel:
            def __init__(self):
                self.vt = SingleScaleInverseMatrixVT()
            def modules(self):
                return [self, self.vt]

        m = _DummyModel()
        stats = install_cached_csr_view_transform(m)
        self.assertEqual(stats['patched_modules'], 1)
        dummy_feats = np.zeros((1, 6, 64, 16, 28), dtype=np.float32)
        dummy_metas = [{'lidar2img': [np.eye(4, dtype=np.float32) for _ in range(6)]}]
        m.vt.get_vt_matrix(dummy_feats, dummy_metas)
        m.vt.get_vt_matrix(dummy_feats, dummy_metas)
        self.assertEqual(m.vt.calls, 1)
        self.assertEqual(stats['misses'], 1)
        self.assertEqual(stats['hits'], 1)

        bank = OnlineStreamingStateBank()
        st = bank.step(np.zeros((200, 200, 16), dtype=np.uint8), np.ones((200, 200, 16), dtype=np.float32))
        self.assertEqual(st['frames_seen'], 1)


if __name__ == '__main__':
    unittest.main()
