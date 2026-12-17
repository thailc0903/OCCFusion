"""Checkpoint adapter. Inputs are past sensor features only."""
from time import perf_counter

import numpy as np
import torch

from tools.forecasting.flow_gt import STATIC_BACKGROUND_CLASS_IDS
from tools.forecasting.kinematic_priors import materialize_horizon_priors


@torch.inference_mode()
def infer(model, prior, device):
    logits, flow = materialize_horizon_priors(
        prior.aligned_labels, prior.aligned_prob, prior.aligned_valid, prior.fused_flow_bev)
    tensors = [torch.from_numpy(x[None]).to(device) for x in (
        prior.aligned_labels, prior.aligned_prob, prior.aligned_valid, prior.rel_times_s,
        prior.fused_flow_bev, prior.source_conf_bev, logits, flow)]
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    start = perf_counter()
    output = model(*tensors)
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    elapsed = (perf_counter() - start) * 1000
    labels = output['occ_logits'][0].argmax(dim=-1).cpu().numpy().astype(np.uint8)
    velocity = output['flow_mps'][0].cpu().numpy()
    velocity[np.isin(labels, (0, *STATIC_BACKGROUND_CLASS_IDS))] = 0
    return (logits.argmax(axis=-1).astype(np.uint8), flow), (labels, velocity), elapsed
