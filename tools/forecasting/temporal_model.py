"""Learned 4D BEV-Collapsed Residual ConvGRU Dual-Head (Occupancy + 3D Flow).

Designed for low-VRAM edge GPUs (RTX 3050 4GB):
- Collapses height Z=16 into 2D BEV channels (FlashOCC-style).
- Steps causally through t-2 -> t-1 -> t via a streaming ConvGRU cell (Tesla-style).
- Multi-scale 2D UNet context (200x200 <-> 100x100 <-> 50x50) captures large
  1.5s vehicle displacements (up to 15-25m = 30-50 voxels).
- Adds zero-initialized learned residuals onto causal SE(3) + kinematic priors
  (Alg 2A + 2B + 2C) so all algorithms reinforce each other without conflict.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from tools.forecasting.flow_gt import DYNAMIC_CLASS_IDS, STATIC_BACKGROUND_CLASS_IDS


class ConvGRUCell2D(nn.Module):
    """Streaming 2D Convolutional GRU cell for BEV temporal memory."""

    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.gates = nn.Conv2d(input_dim + hidden_dim, 2 * hidden_dim, kernel_size=3, padding=1)
        self.candidate = nn.Conv2d(input_dim + hidden_dim, hidden_dim, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor, h: torch.Tensor | None = None) -> torch.Tensor:
        if h is None:
            h = torch.zeros(x.shape[0], self.hidden_dim, x.shape[2], x.shape[3],
                            dtype=x.dtype, device=x.device)
        combined = torch.cat([x, h], dim=1)
        z, r = torch.chunk(torch.sigmoid(self.gates(combined)), 2, dim=1)
        cand = torch.tanh(self.candidate(torch.cat([x, r * h], dim=1)))
        return (1.0 - z) * h + z * cand


class ResBlock2D(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, channels),
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


class MultiScaleBEVContext(nn.Module):
    """Lightweight 3-scale 2D BEV UNet (200 -> 100 -> 50 -> 100 -> 200)."""

    def __init__(self, in_ch: int, base_ch: int = 64):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, base_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, base_ch),
            nn.SiLU(inplace=True),
            ResBlock2D(base_ch),
        )
        self.down1 = nn.Sequential(
            nn.Conv2d(base_ch, base_ch * 2, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, base_ch * 2),
            nn.SiLU(inplace=True),
            ResBlock2D(base_ch * 2),
        )
        self.down2 = nn.Sequential(
            nn.Conv2d(base_ch * 2, base_ch * 2, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, base_ch * 2),
            nn.SiLU(inplace=True),
            ResBlock2D(base_ch * 2),
        )
        self.up1 = nn.Sequential(
            nn.Conv2d(base_ch * 4, base_ch * 2, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, base_ch * 2),
            nn.SiLU(inplace=True),
        )
        self.up0 = nn.Sequential(
            nn.Conv2d(base_ch * 3, base_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, base_ch),
            nn.SiLU(inplace=True),
            ResBlock2D(base_ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f0 = self.stem(x)                                                    # (B, C, 200, 200)
        f1 = self.down1(f0)                                                  # (B, 2C, 100, 100)
        f2 = self.down2(f1)                                                  # (B, 2C, 50, 50)
        u1 = F.interpolate(f2, size=f1.shape[-2:], mode='bilinear', align_corners=False)
        u1 = self.up1(torch.cat([u1, f1], dim=1))                            # (B, 2C, 100, 100)
        u0 = F.interpolate(u1, size=f0.shape[-2:], mode='bilinear', align_corners=False)
        return self.up0(torch.cat([u0, f0], dim=1))                          # (B, C, 200, 200)


class Temporal4DOccFlowNet(nn.Module):
    """Synergistic 4D Occupancy + 3D Flow Forecaster (3 history -> 3 horizons)."""

    def __init__(
        self,
        grid_xyz: tuple[int, int, int] = (200, 200, 16),
        num_classes: int = 17,
        num_horizons: int = 3,
        emb_dim: int = 6,
        bev_dim: int = 64,
        max_delta_flow_mps: float = 18.0,
    ):
        super().__init__()
        self.gx, self.gy, self.gz = grid_xyz
        self.num_classes = num_classes
        self.num_horizons = num_horizons
        self.max_delta_flow_mps = float(max_delta_flow_mps)

        # Class 0..16 + index 17 reserved for unknown/OOB (label 255).
        self.class_emb = nn.Embedding(num_classes + 1, emb_dim)
        per_voxel_dim = emb_dim + 2  # class_emb + max_prob + valid_flag
        in_bev_dim = self.gz * per_voxel_dim + 1  # + relative time offset channel

        self.step_encoder = nn.Sequential(
            nn.Conv2d(in_bev_dim, bev_dim, kernel_size=1, bias=False),
            nn.GroupNorm(8, bev_dim),
            nn.SiLU(inplace=True),
            nn.Conv2d(bev_dim, bev_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, bev_dim),
            nn.SiLU(inplace=True),
        )
        self.gru = ConvGRUCell2D(bev_dim, bev_dim)

        # Fuse recurrent state H_t (bev_dim) + fused_flow_bev (2) + source_conf_bev (3).
        self.context = MultiScaleBEVContext(bev_dim + 5, base_ch=bev_dim)

        self.horizon_adapters = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(bev_dim, bev_dim, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(8, bev_dim),
                nn.SiLU(inplace=True),
                ResBlock2D(bev_dim),
            )
            for _ in range(num_horizons)
        ])
        self.occ_heads = nn.ModuleList([
            nn.Conv2d(bev_dim, self.gz * num_classes, kernel_size=1)
            for _ in range(num_horizons)
        ])
        self.flow_heads = nn.ModuleList([
            nn.Conv2d(bev_dim, self.gz * 3, kernel_size=1)
            for _ in range(num_horizons)
        ])

        # Zero-initialize residual heads so epoch-0 starts cleanly at the causal prior.
        for head in [*self.occ_heads, *self.flow_heads]:
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

        self.occ_residual_scale = nn.Parameter(torch.full((num_horizons,), 0.6))
        self.register_buffer(
            'dynamic_class_indices',
            torch.tensor(list(DYNAMIC_CLASS_IDS), dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            'static_class_indices',
            torch.tensor([0, *STATIC_BACKGROUND_CLASS_IDS], dtype=torch.long),
            persistent=False,
        )

    def encode_step(
        self,
        labels_xyz: torch.Tensor,
        prob_xyz: torch.Tensor,
        valid_xyz: torch.Tensor,
        rel_time_s: torch.Tensor,
    ) -> torch.Tensor:
        """Encode one 3D step (B, X, Y, Z) into BEV features (B, C, X, Y)."""
        b, x, y, z = labels_xyz.shape
        safe_lbl = torch.where(
            labels_xyz == 255,
            torch.full_like(labels_xyz, self.num_classes),
            labels_xyz.clamp(0, self.num_classes - 1),
        ).long()
        emb = self.class_emb(safe_lbl)  # (B, X, Y, Z, emb_dim)
        vox_feat = torch.cat([
            emb,
            prob_xyz.unsqueeze(-1),
            valid_xyz.float().unsqueeze(-1),
        ], dim=-1)  # (B, X, Y, Z, emb_dim + 2)
        # Collapse Z * (emb_dim + 2) into BEV channels: (B, Z*D, X, Y)
        bev_in = vox_feat.permute(0, 3, 4, 1, 2).reshape(b, z * vox_feat.shape[-1], x, y)
        t_chan = rel_time_s.view(b, 1, 1, 1).expand(b, 1, x, y)
        return self.step_encoder(torch.cat([bev_in, t_chan], dim=1))

    def forward(
        self,
        aligned_labels: torch.Tensor,     # (B, 3, 200, 200, 16)
        aligned_prob: torch.Tensor,       # (B, 3, 200, 200, 16)
        aligned_valid: torch.Tensor,      # (B, 3, 200, 200, 16)
        rel_times_s: torch.Tensor,        # (B, 3)
        fused_flow_bev: torch.Tensor,     # (B, 2, 200, 200)
        source_conf_bev: torch.Tensor,    # (B, 3, 200, 200)
        prior_logits: torch.Tensor,       # (B, 3, 200, 200, 16, 17)
        prior_flow_3d: torch.Tensor,      # (B, 3, 200, 200, 16, 3)
    ) -> dict[str, torch.Tensor]:
        b = aligned_labels.shape[0]
        h_state = None
        for step in range(aligned_labels.shape[1]):
            bev_step = self.encode_step(
                aligned_labels[:, step],
                aligned_prob[:, step],
                aligned_valid[:, step],
                rel_times_s[:, step],
            )
            h_state = self.gru(bev_step, h_state)

        # Normalize flow input by 20 m/s for well-conditioned conv activations.
        ctx_in = torch.cat([h_state, fused_flow_bev / 20.0, source_conf_bev], dim=1)
        ctx = self.context(ctx_in)

        occ_logits_list = []
        flow_pred_list = []
        for h_idx in range(self.num_horizons):
            feat_h = self.horizon_adapters[h_idx](ctx)
            delta_occ = self.occ_heads[h_idx](feat_h)  # (B, Z*Cls, X, Y)
            delta_occ = delta_occ.view(b, self.gz, self.num_classes, self.gx, self.gy)
            delta_occ = delta_occ.permute(0, 3, 4, 1, 2).contiguous()  # (B, X, Y, Z, Cls)

            logits_h = prior_logits[:, h_idx] + self.occ_residual_scale[h_idx] * delta_occ

            raw_dflow = self.flow_heads[h_idx](feat_h)  # (B, Z*3, X, Y)
            raw_dflow = raw_dflow.view(b, self.gz, 3, self.gx, self.gy)
            raw_dflow = raw_dflow.permute(0, 3, 4, 1, 2).contiguous()  # (B, X, Y, Z, 3)
            bounded_dflow = torch.tanh(raw_dflow) * self.max_delta_flow_mps

            probs_h = torch.softmax(logits_h, dim=-1)
            dyn_prob = probs_h.index_select(-1, self.dynamic_class_indices).sum(dim=-1, keepdim=True)
            stat_prob = probs_h.index_select(-1, self.static_class_indices).sum(dim=-1, keepdim=True)

            # Preserve causal prior velocity; apply learned residual on dynamic likelihood,
            # and softly damp velocity where static/free background dominates (>0.85).
            keep_gate = torch.clamp((0.92 - stat_prob) / 0.35, 0.0, 1.0)
            flow_h = keep_gate * prior_flow_3d[:, h_idx] + dyn_prob * bounded_dflow

            occ_logits_list.append(logits_h)
            flow_pred_list.append(flow_h)

        return dict(
            occ_logits=torch.stack(occ_logits_list, dim=1),   # (B, 3, 200, 200, 16, 17)
            flow_mps=torch.stack(flow_pred_list, dim=1),      # (B, 3, 200, 200, 16, 3)
            streaming_state=h_state,                          # (B, C, 200, 200)
        )


def temporal_multitask_loss(
    occ_logits: torch.Tensor,          # (B, 3, X, Y, Z, 17)
    flow_pred: torch.Tensor,           # (B, 3, X, Y, Z, 3)
    target_labels: torch.Tensor,       # (B, 3, X, Y, Z) long, 255 = ignore
    target_flow: torch.Tensor,         # (B, 3, X, Y, Z, 3) float32
    dynamic_flow_valid: torch.Tensor,  # (B, 3, X, Y, Z) bool
    static_flow_valid: torch.Tensor,   # (B, 3, X, Y, Z) bool
) -> tuple[torch.Tensor, dict[str, float]]:
    """Complementary semantic occupancy + binary IoU Dice + dynamic/static flow loss."""
    device = occ_logits.device
    num_cls = occ_logits.shape[-1]

    # Mild foreground boosting so rare/small dynamic objects are not drowned by free space.
    cls_weights = torch.ones(num_cls, device=device, dtype=torch.float32)
    cls_weights[0] = 0.45
    for cid in DYNAMIC_CLASS_IDS:
        cls_weights[cid] = 2.2

    flat_logits = occ_logits.reshape(-1, num_cls)
    flat_targets = target_labels.reshape(-1).long()
    ce_loss = F.cross_entropy(flat_logits, flat_targets, weight=cls_weights, ignore_index=255)

    valid_mask = target_labels != 255
    probs = torch.softmax(occ_logits, dim=-1)
    occ_prob = 1.0 - probs[..., 0]
    occ_gt = ((target_labels > 0) & valid_mask).float()
    v_f = valid_mask.float()
    inter = (occ_prob * occ_gt * v_f).sum()
    denom = ((occ_prob + occ_gt) * v_f).sum().clamp(min=1.0)
    geo_dice_loss = 1.0 - (2.0 * inter / denom)

    # Flow losses on separated dynamic and static valid masks (L1 favors exact zero
    # median on stationary/parked vehicles while tracking true moving displacements).
    if dynamic_flow_valid.any():
        diff_dyn = flow_pred[dynamic_flow_valid] - target_flow[dynamic_flow_valid]
        epe_dyn = torch.linalg.norm(diff_dyn, dim=-1).mean()
        l1_dyn = torch.abs(diff_dyn).sum(dim=-1).mean()
        flow_dyn_loss = 0.65 * l1_dyn + 0.35 * epe_dyn
    else:
        flow_dyn_loss = occ_logits.sum() * 0.0

    if static_flow_valid.any():
        flow_stat_loss = torch.abs(flow_pred[static_flow_valid]).sum(dim=-1).mean()
    else:
        flow_stat_loss = occ_logits.sum() * 0.0

    total = ce_loss + 0.5 * geo_dice_loss + 0.60 * flow_dyn_loss + 0.30 * flow_stat_loss
    stats = dict(
        total=float(total.detach().item()),
        ce=float(ce_loss.detach().item()),
        geo_dice=float(geo_dice_loss.detach().item()),
        flow_dyn=float(flow_dyn_loss.detach().item()),
        flow_stat=float(flow_stat_loss.detach().item()),
    )
    return total, stats
