"""Unit tests for Phase 1: 4D Temporal Occupancy + Multi-Source Flow + EPE/ADE/FDE."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]

try:
    import numpy as np
except ImportError:
    np = None

try:
    import torch
except ImportError:
    torch = None


class ManifestAndPathContractTests(unittest.TestCase):
    """Standard-library tests verifying real post-cache manifests and path confinement."""

    def test_post_cache_readiness_has_147_train_and_26_disjoint_val_windows(self):
        readiness_dir = ROOT / 'work/forecasting/training_readiness_after_cache_v1'
        if not readiness_dir.is_dir():
            self.skipTest('Post-cache readiness directory not present')
        rep = json.loads((readiness_dir / 'readiness_report.json').read_bytes())
        tm = json.loads((readiness_dir / 'train_manifest.json').read_bytes())
        vm = json.loads((readiness_dir / 'validation_manifest.json').read_bytes())
        pers = json.loads((ROOT / 'work/forecasting/persistence_v1/forecasting_report.json').read_bytes())

        self.assertEqual(rep['status'], 'ready')
        self.assertEqual(rep['blockers'], [])
        self.assertTrue(set(tm['official_scenes']).isdisjoint(set(vm['official_scenes'])))
        self.assertEqual(vm['purpose'], 'evaluation_only_not_training')

        ready_train = [w for w in tm['windows'] if w['status'] == 'ready']
        ready_val = [w for w in vm['windows'] if w['status'] == 'ready']
        self.assertEqual(len(ready_train), 147)
        self.assertEqual(len(ready_val), 26)
        self.assertEqual([w['window_id'] for w in ready_val], pers['selected_window_ids'])


@unittest.skipIf(np is None, 'NumPy required for geometric and flow tests')
class FlowGTAndEvaluatorTests(unittest.TestCase):
    def test_resolve_repo_path_maps_wsl_canonical_and_blocks_escape(self):
        from tools.forecasting.flow_gt import resolve_repo_path
        p = resolve_repo_path('/mnt/d/New folder/OCCFusion/configs/OccFusion.py', root=ROOT)
        self.assertEqual(p, (ROOT / 'configs/OccFusion.py').resolve())
        with self.assertRaisesRegex(ValueError, 'escapes'):
            resolve_repo_path('/mnt/d/New folder/OCCFusion/../outside.txt', root=ROOT)

    def test_oriented_box_wlh_forward_x_and_lateral_y(self):
        from tools.forecasting.flow_gt import OrientedBox3D
        # width = 2.0 (along Y), length = 4.6 (along X), height = 1.6 (along Z)
        box = OrientedBox3D(
            instance_token='inst-1',
            class_id=4,
            center=np.array([10.0, 5.0, 0.0]),
            size_wlh=np.array([2.0, 4.6, 1.6]),
            rotation=np.eye(3),
        )
        pts = np.array([
            [12.2, 5.0, 0.0],   # inside along length (+2.2 <= 2.3)
            [10.0, 6.5, 0.0],   # outside along width (+1.5 > 1.0 + 0.25)
        ])
        mask = box.contains_points(pts, margin=0.25)
        self.assertEqual(mask.tolist(), [True, False])

    def test_pooled_epe_ade_fde_hand_computed_values(self):
        from tools.forecasting.flow_gt import (
            DynamicTrackGT,
            FlowMetricsAccumulator,
            HorizonFlowTarget,
        )
        grid = (200, 200, 16)
        targets = []
        pred = np.zeros((3, *grid, 3), dtype=np.float32)

        for h_idx, h_us in enumerate((500_000, 1_000_000, 1_500_000)):
            gt_flow = np.zeros((*grid, 3), dtype=np.float32)
            dyn_valid = np.zeros(grid, dtype=bool)
            stat_valid = np.zeros(grid, dtype=bool)
            # True car moving +6 m/s along X at cell (100, 100, 4)
            gt_flow[100, 100, 4] = [6.0, 0.0, 0.0]
            dyn_valid[100, 100, 4] = True
            stat_valid[50, 50, 2] = True
            targets.append(HorizonFlowTarget(
                horizon_us=h_us, dt_step_s=0.5,
                flow_mps=gt_flow, dynamic_valid=dyn_valid,
                static_valid=stat_valid, matched_dynamic_instances=1,
            ))
            # Predicted +4 m/s along X everywhere inside car box -> EPE = 2.0 m/s
            pred[h_idx, 95:115, 95:105, 2:8, 0] = 4.0

        track = DynamicTrackGT(
            instance_token='car-1',
            class_id=4,
            anchor_center=np.array([0.0, 0.0, -2.5]),
            size_wlh=np.array([2.0, 4.0, 1.6]),
            anchor_rotation=np.eye(3),
            future_centers=np.array([
                [3.0, 0.0, -2.5],   # +0.5s at 6 m/s
                [6.0, 0.0, -2.5],   # +1.0s at 6 m/s
                [9.0, 0.0, -2.5],   # +1.5s at 6 m/s
            ]),
            step_dt_s=np.array([0.5, 0.5, 0.5]),
        )

        acc_zero = FlowMetricsAccumulator()
        acc_zero.update(np.zeros_like(pred), targets, [track])
        sum_zero = acc_zero.summarize()
        self.assertAlmostEqual(sum_zero['pooled_dynamic_epe_mps'], 6.0, places=5)
        self.assertAlmostEqual(sum_zero['pooled_static_epe_mps'], 0.0, places=5)
        self.assertAlmostEqual(sum_zero['ADE_m'], 6.0, places=5)   # mean(3, 6, 9)
        self.assertAlmostEqual(sum_zero['FDE_m'], 9.0, places=5)

        acc_pred = FlowMetricsAccumulator()
        acc_pred.update(pred, targets, [track])
        sum_pred = acc_pred.summarize()
        self.assertAlmostEqual(sum_pred['pooled_dynamic_epe_mps'], 2.0, places=5)
        # Predicted centers at 4 m/s: [2, 4, 6] vs GT [3, 6, 9] -> errors [1, 2, 3]
        self.assertAlmostEqual(sum_pred['ADE_m'], 2.0, places=5)
        self.assertAlmostEqual(sum_pred['FDE_m'], 3.0, places=5)


@unittest.skipIf(np is None, 'NumPy required for kinematic prior tests')
class KinematicPriorTests(unittest.TestCase):
    def test_fast_warp_grid_is_bitwise_equivalent_to_pull_labels(self):
        from tools.forecasting.geometry import pull_labels
        from tools.forecasting.kinematic_priors import fast_warp_grid
        rng = np.random.default_rng(42)
        src = rng.integers(0, 17, size=(200, 200, 16), dtype=np.uint8)
        src[rng.random((200, 200, 16)) < 0.05] = 255
        prob = rng.random((200, 200, 16), dtype=np.float32)

        yaw = 0.27
        c, s = np.cos(yaw), np.sin(yaw)
        mat = np.array([
            [c, -s, 0.0, 2.35],
            [s,  c, 0.0, -1.15],
            [0.0, 0.0, 1.0, 0.25],
            [0.0, 0.0, 0.0, 1.0],
        ], dtype=np.float64)
        ref = pull_labels(src, mat)
        fast, w_prob = fast_warp_grid(src, mat, source_prob=prob, fill_prob=0.0)
        self.assertTrue(np.array_equal(fast.labels, ref.labels))
        self.assertTrue(np.array_equal(fast.in_bounds, ref.in_bounds))
        self.assertTrue(np.array_equal(fast.known, ref.known))
        self.assertTrue(np.array_equal(fast.valid, ref.valid))
        self.assertEqual(w_prob.shape, (200, 200, 16))

    def test_causal_cutoff_rejects_future_history_timestamp(self):
        from tools.forecasting.kinematic_priors import build_causal_prior
        lbl = np.zeros((3, 200, 200, 16), dtype=np.uint8)
        prb = np.full((3, 200, 200, 16), 0.9, dtype=np.float32)
        val = np.ones((3, 200, 200, 16), dtype=bool)
        with self.assertRaisesRegex(ValueError, 'Noncausal'):
            build_causal_prior(lbl, prb, val, (100, 200, 301), input_cutoff_us=300)

    def test_history_cluster_flow_and_dynamic_advection(self):
        from tools.forecasting.kinematic_priors import build_causal_prior
        lbl = np.zeros((3, 200, 200, 16), dtype=np.uint8)
        prb = np.full((3, 200, 200, 16), 0.92, dtype=np.float32)
        val = np.ones((3, 200, 200, 16), dtype=bool)
        # Car (class 4) moving +4 cells (+2.0 m) every 0.5 s => +4.0 m/s along +X
        lbl[0, 92:96, 100:103, 3:6] = 4
        lbl[1, 96:100, 100:103, 3:6] = 4
        lbl[2, 100:104, 100:103, 3:6] = 4

        prior = build_causal_prior(
            lbl, prb, val,
            timestamps_us=(0, 500_000, 1_000_000),
            input_cutoff_us=1_000_000,
        )
        vx = float(prior.fused_flow_bev[0, 101, 101])
        self.assertAlmostEqual(vx, 4.0, delta=0.5)
        # At +1.0s (horizon idx 1), car shifts by +4.0 m = +8 cells -> [108:112]
        pred_1s = prior.prior_logits[1].argmax(axis=-1)
        self.assertTrue((pred_1s[108:112, 100:103, 3:6] == 4).all())


@unittest.skipIf(torch is None or np is None, 'PyTorch and NumPy required for neural head tests')
class Neural4DModelTests(unittest.TestCase):
    def test_zero_init_matches_causal_prior_and_backpropagates(self):
        from tools.forecasting.temporal_model import (
            Temporal4DOccFlowNet,
            temporal_multitask_loss,
        )
        gx, gy, gz = 32, 32, 16
        model = Temporal4DOccFlowNet(grid_xyz=(gx, gy, gz), bev_dim=16)

        lbl = torch.zeros((1, 3, gx, gy, gz), dtype=torch.uint8)
        lbl[:, 2, 10:14, 10:14, 2:5] = 4  # car
        prb = torch.full((1, 3, gx, gy, gz), 0.9, dtype=torch.float32)
        val = torch.ones((1, 3, gx, gy, gz), dtype=torch.bool)
        rt = torch.tensor([[-1.0, -0.5, 0.0]], dtype=torch.float32)
        fbev = torch.zeros((1, 2, gx, gy), dtype=torch.float32)
        fbev[:, 0, 10:14, 10:14] = 5.0
        cbev = torch.zeros((1, 3, gx, gy), dtype=torch.float32)

        prior_logits = torch.full((1, 3, gx, gy, gz, 17), -3.0, dtype=torch.float32)
        prior_logits[..., 0] = 2.0
        prior_logits[:, :, 12:16, 10:14, 2:5, 4] = 4.5
        prior_flow = torch.zeros((1, 3, gx, gy, gz, 3), dtype=torch.float32)
        prior_flow[:, :, 12:16, 10:14, 2:5, 0] = 5.0

        out = model(lbl, prb, val, rt, fbev, cbev, prior_logits, prior_flow)
        # At zero-init, occ_logits must equal prior_logits exactly!
        self.assertTrue(torch.allclose(out['occ_logits'], prior_logits, atol=1e-6))

        target_lbl = torch.zeros((1, 3, gx, gy, gz), dtype=torch.long)
        target_lbl[:, :, 12:16, 10:14, 2:5] = 4
        target_flow = prior_flow.clone()
        dyn_valid = torch.zeros((1, 3, gx, gy, gz), dtype=torch.bool)
        dyn_valid[:, :, 12:16, 10:14, 2:5] = True
        stat_valid = ~dyn_valid

        loss, stats = temporal_multitask_loss(
            out['occ_logits'], out['flow_mps'],
            target_lbl, target_flow, dyn_valid, stat_valid,
        )
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        grad_norms = [p.grad.norm().item() for p in model.parameters() if p.grad is not None]
        self.assertGreater(len(grad_norms), 0)
        self.assertGreater(max(grad_norms), 0.0)


if __name__ == '__main__':
    unittest.main()
