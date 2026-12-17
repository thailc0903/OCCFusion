"""Small CPU fixtures for the actual OCCFusion modules. No model build or weights."""
from pathlib import Path

import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('mmdet3d')
from mmengine.config import Config

from occfusion.bottleneckaspp import BottleNeckASPP
from occfusion.fusion import DynamicFusion2D, DynamicFusion3D
from occfusion.loss import geo_scal_loss, sem_scal_loss
from occfusion.occhead import OccHead
from occfusion.svfe import SVFE, VFE
from occfusion.window_attention import ShiftWindowMSA
from tools.benchmark_fusion_robustness import CONFIG_SPECS


@pytest.mark.parametrize('name,checkpoint', [
    ('CL', 'Cam_Lidar'), ('CR', 'Cam_Radar'), ('CLR', 'Cam_Lidar_Radar'),
])
def test_mini_configs_are_gt_free(name, checkpoint):
    cfg = Config.fromfile(str(Path(__file__).resolve().parents[1] / CONFIG_SPECS[name]))
    assert cfg.load_from == f'ckpt/{checkpoint}_Atten3D.pth'
    for block in (cfg, cfg.model, cfg.model.view_transformer):
        assert block.use_lidar == ('L' in name)
        assert block.use_radar == ('R' in name)
    assert cfg.test_dataloader is cfg.test_evaluator is cfg.train_dataloader is None
    assert cfg.camera_order[0] == 'CAM_FRONT' and len(set(cfg.camera_order)) == 6
    assert len(set(cfg.radar_order)) == 5
    assert all('Occupancy' not in step.type for step in cfg.inference_pipeline)


@pytest.mark.parametrize('layer,shape', [
    (DynamicFusion2D, (5, 7)), (DynamicFusion3D, (5, 7, 3)),
])
def test_fusion_channel_gate_and_gradient(layer, shape):
    module = layer(3, 8).eval()
    x = torch.randn(2, 3, *shape, requires_grad=True)
    result = module(x)
    assert result.shape == (2, 8, *shape)
    assert ((result >= 0) & (result <= module.refine(x))).all()
    result.sum().backward()
    assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0


def test_aspp_zero_residual_is_identity():
    module = BottleNeckASPP(8, 8, [1, 2, 3]).eval()
    torch.nn.init.zeros_(module.out_conv[0].weight)
    x = torch.randn(2, 8, 7, 11)
    torch.testing.assert_close(module(x), x)


@pytest.mark.parametrize('shift', [0, 1, 2])
def test_window_attention_padding_and_partition(shift):
    module = ShiftWindowMSA(8, 2, window_size=3, shift_size=shift).eval()
    x = torch.randn(2, 6, 9, 8)
    windows = module.window_partition(x)
    torch.testing.assert_close(module.window_reverse(windows, 6, 9), x)
    query = torch.randn(2, 35, 8, requires_grad=True)
    out = module(query, (5, 7))
    assert out.shape == query.shape
    out.square().mean().backward()
    assert torch.isfinite(query.grad).all()


def test_sparse_voxel_axes_and_empty_cells():
    module = SVFE(3, 5, (4, 5, 2)).eval()
    coords = torch.tensor([[1, 2, 3], [0, 3, 4]])
    feats = torch.tensor([[1., 2.], [3., 4.]])
    dense = module.voxel_indexing(feats, coords)
    assert dense.shape == (2, 2, 4, 5)
    assert dense.count_nonzero() == 4
    torch.testing.assert_close(dense[:, 1, 2, 3], feats[0])
    torch.testing.assert_close(dense[:, 0, 3, 4], feats[1])
    out = module([torch.rand(2, 3, 5)], [coords])
    assert out.shape == (1, 64, 4, 5, 2)
    assert out[:, :, 1].count_nonzero() == 0


def test_vfe_padding_is_zero():
    mask = torch.tensor([[True, False, True], [False, False, False]])
    out = VFE(5, 8, 3).eval()(torch.randn(2, 3, 5), mask)
    assert out.shape == (2, 3, 8) and not out[~mask].count_nonzero()


@pytest.mark.parametrize('classes', [17, 20])
def test_head_training_scales_and_eval_xyz(classes):
    head = OccHead([8, 4], classes)
    inputs = [torch.rand(2, 8, 5, 7, 3), torch.rand(2, 4, 2, 3, 1)]
    levels = head.train()(inputs)
    assert [tuple(x.shape) for x in levels] == [(2, 5, 7, 3, classes), (2, 2, 3, 1, classes)]
    torch.testing.assert_close(head.eval()(inputs), levels[0])
    torch.testing.assert_close(levels[0][:, 1, 2, 0], head.mlp_occs[0](inputs[0][:, :, 1, 2, 0]))


@pytest.mark.parametrize('loss', [geo_scal_loss, sem_scal_loss])
def test_scaling_losses_ignore_unknown_and_reward_correct_logits(loss):
    labels = torch.tensor([0, 1, 2, 255]).view(1, 1, 1, 4)
    logits = torch.eye(3, 4).view(1, 3, 1, 1, 4).requires_grad_()
    actual = loss(logits, labels)
    assert 0 < actual < loss(-logits, labels)
    actual.backward()
    assert torch.isfinite(logits.grad).all()
    assert not logits.grad[..., -1].count_nonzero()
