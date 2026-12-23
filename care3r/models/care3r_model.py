"""CARE3R reconstruction model with VGGT-Omega and an EoMT-style instrument head."""
import os
import sys
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..utils.geometry import homogenize_points, se3_inverse
from .layers.scale_head import SingleHead
from .layers.eomt import EoMT

# Prefer an installed VGGT-Omega package. A local checkout can be used explicitly.
if (source_root := os.environ.get("VGGT_OMEGA_ROOT")):
    sys.path.insert(0, source_root)

from vggt_omega.models.aggregator import Aggregator  # noqa: E402
from vggt_omega.models.heads import CameraHead, DenseHead  # noqa: E402
from vggt_omega.utils.pose_enc import encoding_to_camera  # noqa: E402


def freeze_all_params(modules):
    for module in modules:
        try:
            for _, param in module.named_parameters():
                param.requires_grad = False
        except AttributeError:
            module.requires_grad = False


class SegHead(nn.Module):
    """Standalone EoMT-style segmentation head.

    A small self-attention trunk that fuses learnable segmentation queries
    with the per-frame patch tokens, followed by the Pi3 ``EoMT`` mask/class
    predictor. Uses standard ``nn.TransformerEncoderLayer`` blocks (rather than
    VGGT-Omega's ``SelfAttentionBlock``, whose ``mask_k_bias`` mechanism relies
    on a pretrained NaN-filled bias mask and is unstable from random init).
    Kept fully separate from the aggregator so the backbone stays untouched.
    """

    def __init__(self, embed_dim, num_classes, num_q, patch_size=16, depth=4):
        super().__init__()
        self.num_q = num_q
        self.embed_dim = embed_dim
        # Learnable segmentation queries (shared across frames).
        self.seg_query = nn.Parameter(torch.zeros(1, num_q, embed_dim))
        nn.init.trunc_normal_(self.seg_query, std=0.02)
        self.in_norm = nn.LayerNorm(embed_dim, eps=1e-5)
        self.trunk = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=embed_dim,
                nhead=16,
                dim_feedforward=embed_dim * 4,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            for _ in range(depth)
        ])
        self.out_norm = nn.LayerNorm(embed_dim, eps=1e-5)
        self.segmentor = EoMT(embed_dim, num_classes, num_q, patch_size=patch_size)

    def forward(self, patch_tokens, patch_h, patch_w):
        """patch_tokens: [B*N, P, embed_dim] (patch tokens only, no specials)."""
        bn, num_patch, _ = patch_tokens.shape
        x = self.in_norm(patch_tokens)
        q = self.seg_query.expand(bn, -1, -1)
        # [seg_q | patch] so EoMT can slice queries from the front.
        x = torch.cat([q, x], dim=1)
        for blk in self.trunk:
            x = blk(x)
        x = self.out_norm(x)
        # EoMT expects patch_start_idx = num_q (queries are prepended).
        mask_logits, class_logits = self.segmentor(x, self.num_q, patch_h, patch_w)
        return mask_logits, class_logits


class Care3rModel(nn.Module):
    """CARE3R model with a VGGT-Omega aggregator backbone."""

    def __init__(
        self,
        num_classes=2,
        seg_num_q=100,
        train_conf=False,
        freeze_backbone=False,
        freeze_backbone_blocks=0,
        vggt_omega_ckpt=None,
        patch_size=16,
        embed_dim=1024,
        ckpt=None,
        use_scale_head=True,
        scale_kv_dense=True,
        inference_output=False,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.num_classes = num_classes
        self.seg_num_q = seg_num_q
        self.train_conf = train_conf
        self.inference_output = inference_output
        self.use_scale_head = use_scale_head
        # scale_kv_dense: scale-query KV = register tokens only (False, baseline)
        # vs register + all dense patch tokens (True). Must match the trained run.
        self.scale_kv_dense = scale_kv_dense

        # ----------------------
        #  VGGT-Omega backbone
        # ----------------------
        self.aggregator = Aggregator(patch_size=patch_size, embed_dim=embed_dim)
        # DenseHead / CameraHead consume cat([frame, inter_frame]) -> 2*embed_dim.
        self.dense_head = DenseHead(dim_in=2 * embed_dim, patch_size=patch_size)
        self.camera_head = CameraHead(dim_in=2 * embed_dim)

        # Load gated VGGT-Omega pretrained weights into the three backbone parts.
        self._load_vggt_omega_weights(vggt_omega_ckpt)

        # ----------------------
        #  Pi3 downstream heads
        # ----------------------
        # Scale prediction: a learnable scale query cross-attends to the
        # aggregator's register tokens (mirrors the train model). Absent in
        # metric-mode checkpoints (use_scale_head=False) -> metric_scale=None.
        if self.use_scale_head:
            scale_dim = 2 * embed_dim
            self.scale_query = nn.Parameter(torch.zeros(1, 1, scale_dim))
            nn.init.trunc_normal_(self.scale_query, std=1e-6)
            self.scale_xattn = nn.MultiheadAttention(
                scale_dim, num_heads=8, batch_first=True
            )
            self.scale_norm = nn.LayerNorm(scale_dim)
            self.scale_head = SingleHead(scale_dim)
        # Project the 2*embed_dim cached patch tokens down to embed_dim for seg.
        self.seg_in_proj = nn.Linear(2 * embed_dim, embed_dim)
        # Standalone segmentation head (does not touch the aggregator).
        self.seg_head = SegHead(
            embed_dim, num_classes, seg_num_q, patch_size=patch_size
        )

        if freeze_backbone and freeze_backbone_blocks:
            raise ValueError("Use one backbone freezing mode")
        if freeze_backbone:
            freeze_all_params([self.aggregator])
        if freeze_backbone_blocks:
            k = int(freeze_backbone_blocks)
            depth = len(self.aggregator.frame_blocks)
            if not 0 < k <= depth:
                raise ValueError(
                    f"freeze_backbone_blocks must be in 1..{depth}, got {k}"
                )
            mods = [self.aggregator.patch_embed]
            mods += list(self.aggregator.frame_blocks[:k])
            mods += list(self.aggregator.inter_frame_blocks[:k])
            freeze_all_params(mods)
            self.aggregator.camera_token.requires_grad = False
            self.aggregator.register_token.requires_grad = False
            n_frz = sum(p.numel() for m in mods for p in m.parameters())
            n_frz += self.aggregator.camera_token.numel()
            n_frz += self.aggregator.register_token.numel()
            n_all = sum(p.numel() for p in self.parameters())
            print(
                f"[Care3rModel] froze first {k}/{depth} aggregator levels + "
                f"patch_embed: {n_frz/1e6:.0f}M / {n_all/1e6:.0f}M params "
                f"({100*n_frz/n_all:.0f}%)"
            )

        if ckpt:
            from ..checkpoint import read_state_dict
            self.load_state_dict(read_state_dict(ckpt), strict=True)

    def _load_vggt_omega_weights(self, ckpt_path):
        if not ckpt_path:
            return
        if not os.path.isfile(ckpt_path):
            raise FileNotFoundError(ckpt_path)
        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        if isinstance(state, dict) and "model" in state and "aggregator" not in str(
            next(iter(state.keys()))
        ):
            state = state["model"]
        # The released VGGTOmega state_dict keys are prefixed aggregator.* /
        # dense_head.* / camera_head.* which match our attribute names, so a
        # direct (non-strict) load lands them in the right submodules.
        res = self.load_state_dict(state, strict=False)
        n_missing = len(res.missing_keys)
        n_unexp = len(res.unexpected_keys)
        print(
            f"[Care3rModel] Loaded VGGT-Omega weights from {ckpt_path}: "
            f"{n_missing} missing (new heads), {n_unexp} unexpected."
        )


    def _pose_enc_to_c2w(self, pose_enc, H, W):
        """pose_enc [B,N,9] -> camera-to-world SE(3) [B,N,4,4] + intrinsics [B,N,3,3]."""
        # Normalise quaternion (indices 3:7) so quat_to_mat is numerically stable.
        # Build via concat (NOT inplace slice-assign) to avoid modifying a tensor
        # needed for autograd (inplace on a view breaks the backward graph).
        t   = pose_enc[..., :3]
        q   = pose_enc[..., 3:7]
        fov = pose_enc[..., 7:]
        q   = q / (q.norm(dim=-1, keepdim=True) + 1e-8)
        pose_enc_safe = torch.cat([t, q, fov], dim=-1)
        # encoding_to_camera returns w2c extrinsics [...,3,4] (R|T) and a 3x3 K.
        extr_w2c_3x4, intr = encoding_to_camera(pose_enc_safe, (H, W), build_intrinsics=True)
        B, N = extr_w2c_3x4.shape[:2]
        bottom = torch.tensor(
            [0, 0, 0, 1], device=extr_w2c_3x4.device, dtype=extr_w2c_3x4.dtype
        ).view(1, 1, 1, 4).expand(B, N, 1, 4)
        w2c = torch.cat([extr_w2c_3x4, bottom], dim=-2)  # [B,N,4,4]
        # se3_inverse's bottom-row builder is brittle for 4-D batched input;
        # flatten to [B*N,4,4] for a robust inverse, then restore shape.
        c2w = se3_inverse(w2c.reshape(B * N, 4, 4)).reshape(B, N, 4, 4)
        return c2w, intr

    def _unproject(self, depth, intr):
        """depth [B,N,H,W,1], intr [B,N,3,3] -> local_points [B,N,H,W,3] (camera frame)."""
        B, N, H, W, _ = depth.shape
        z = depth[..., 0]  # [B,N,H,W]
        device, dtype = depth.device, depth.dtype
        v, u = torch.meshgrid(
            torch.arange(H, device=device, dtype=dtype),
            torch.arange(W, device=device, dtype=dtype),
            indexing="ij",
        )
        u = u.view(1, 1, H, W)
        v = v.view(1, 1, H, W)
        fx = intr[..., 0, 0].view(B, N, 1, 1)
        fy = intr[..., 1, 1].view(B, N, 1, 1)
        cx = intr[..., 0, 2].view(B, N, 1, 1)
        cy = intr[..., 1, 2].view(B, N, 1, 1)
        x = (u - cx) / fx * z
        y = (v - cy) / fy * z
        return torch.stack([x, y, z], dim=-1)  # [B,N,H,W,3]

    def forward(self, imgs):
        # NOTE: VGGT-Omega's Aggregator normalizes internally (ResNet mean/std),
        # so we feed raw [0,1] imgs and do NOT pre-normalize.
        B, N, _, H, W = imgs.shape
        patch_h, patch_w = H // self.patch_size, W // self.patch_size

        agg_list, patch_start = self.aggregator(imgs)
        final = agg_list[-1]  # [B,N,T,2*embed_dim]

        # depth + confidence (DenseHead handles its own fp32 autocast region)
        depth, depth_conf = self.dense_head(agg_list, imgs, patch_start)  # [B,N,h,w,1],[B,N,h,w]

        with torch.amp.autocast(device_type="cuda", enabled=False):
            depth = depth.float()
            # Numerical guard: clamp depth = exp(logits) to a generous mm ceiling
            # (mirrors the train model) so a degenerate prediction can't produce
            # inf local_points at inference time.
            depth = depth.clamp(min=1e-4, max=1e4)

            # camera: pose_enc -> c2w SE(3) + predicted intrinsics
            pose_enc = self.camera_head(agg_list, patch_start).float()  # [B,N,9]
            camera_poses, intr = self._pose_enc_to_c2w(pose_enc, H, W)

            # geometry: unproject predicted depth with predicted intrinsics
            local_points = self._unproject(depth, intr)  # [B,N,H,W,3] camera frame
            points = torch.einsum(
                "bnij, bnhwj -> bnhwi", camera_poses, homogenize_points(local_points)
            )[..., :3]

            # metric scale: a learnable scale query cross-attends to the
            # aggregator's register tokens (skip the camera token at idx 0).
            if self.use_scale_head:
                reg_tokens = final[:, :, 1:patch_start, :].float()  # [B,N,16,2*embed]
                if self.scale_kv_dense:
                    patch_tok = final[:, :, patch_start:, :].float()  # [B,N,P,2*embed]
                    kv = torch.cat([reg_tokens, patch_tok], dim=2)    # [B,N,16+P,2*embed]
                else:
                    kv = reg_tokens
                kv = kv.reshape(B * N, kv.shape[2], -1)
                q = self.scale_query.expand(kv.shape[0], -1, -1)  # [B*N,1,2*embed]
                attn_out, _ = self.scale_xattn(q, kv, kv)         # [B*N,1,2*embed]
                attn_out = self.scale_norm(attn_out + q)
                scale = self.scale_head(attn_out).reshape(B, N, -1)  # [B,N,1]
                # one scale per scene (match Pi3 [B,1] contract): mean over frames.
                # Clamp log-scale before exp (mirrors the train model) to avoid
                # overflow from a degenerate prediction.
                scale = scale.mean(dim=1).clamp(-10.0, 10.0).exp()  # [B,1]
            else:
                # metric mode: model outputs absolute geometry, no scale estimation
                scale = None

            conf = depth_conf[..., None].float() if self.train_conf or self.inference_output else None

        # segmentation (independent head; patch tokens only)
        patch_tokens = final[:, :, patch_start:, :]  # [B,N,P,2*embed]
        # project 2*embed -> embed for the seg head input
        patch_tokens = patch_tokens.reshape(B * N, patch_h * patch_w, -1)
        mask_logits, class_logits = self.seg_head(
            self.seg_in_proj(patch_tokens), patch_h, patch_w
        )  # mask_logits [BN, q, h, w], class_logits [BN, q, C+1]

        pred_segs = None
        if self.inference_output:
            mask_logits = F.interpolate(mask_logits, (H, W), mode="bilinear", align_corners=False)
            scores = torch.einsum(
                "bqhw,bqc->bchw",
                mask_logits.sigmoid(), class_logits.softmax(dim=-1)[..., :-1],
            )
            pred_segs = scores.argmax(1).reshape(B, N, H, W, 1)
        mask_logits = mask_logits.reshape(B, N, *mask_logits.shape[1:]).float()
        class_logits = class_logits.reshape(B, N, *class_logits.shape[1:]).float()

        return dict(
            points=points,
            local_points=local_points,
            mask_logits=mask_logits,
            class_logits=class_logits,
            conf=conf,
            camera_poses=camera_poses,
            metric_scale=scale,
            segs=pred_segs,
            intrinsics=intr,
        )
