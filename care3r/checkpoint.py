"""Load local CARE3R checkpoints without initializing any external weights."""

from pathlib import Path

import torch


def read_state_dict(checkpoint):
    path = Path(checkpoint).expanduser()
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file
        state = load_file(str(path), device="cpu")
    else:
        state = torch.load(path, weights_only=True, map_location="cpu")
    if not isinstance(state, dict) or any(not torch.is_tensor(v) for v in state.values()):
        raise ValueError(f"{path} must contain a flat model state dict")
    return state


def load_model(checkpoint, device="cuda", scale_kv_dense=True):
    from .models.care3r_model import Care3rModel

    state = read_state_dict(checkpoint)
    query = state["seg_head.seg_query"]
    classes = state["seg_head.segmentor.class_head.bias"].numel() - 1
    model = Care3rModel(
        num_classes=classes,
        seg_num_q=query.shape[1],
        embed_dim=query.shape[2],
        freeze_backbone=True,
        scale_kv_dense=scale_kv_dense,
        use_scale_head="scale_query" in state,
        inference_output=True,
    )
    model.load_state_dict(state, strict=True, assign=True)
    return model.to(device).eval()
