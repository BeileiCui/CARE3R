# ---------------------------------------------------------------
# © 2025 Mobile Perception Systems Lab at TU/e. All rights reserved.
# Licensed under the MIT License.
#
# Portions of this file are adapted from the timm library by Ross Wightman,
# used under the Apache 2.0 License.
# ---------------------------------------------------------------

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from timm.layers import LayerNorm2d

class ScaleBlock(nn.Module):
    def __init__(self, embed_dim, conv1_layer=nn.ConvTranspose2d):
        super().__init__()

        self.conv1 = conv1_layer(
            embed_dim,
            embed_dim,
            kernel_size=2,
            stride=2,
        )
        self.act = nn.GELU()
        self.conv2 = nn.Conv2d(
            embed_dim,
            embed_dim,
            kernel_size=3,
            padding=1,
            groups=embed_dim,
            bias=False,
        )
        self.norm = LayerNorm2d(embed_dim)

    def forward(self, x):
        x = self.conv1(x)
        x = self.act(x)
        x = self.conv2(x)
        x = self.norm(x)

        return x

class EoMT(nn.Module):
    def __init__(
        self,
        embed_dim,
        num_classes,
        num_q,
        patch_size=14,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_q = num_q

        self.class_head = nn.Linear(embed_dim, num_classes + 1)

        self.mask_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )

        num_upscale = max(1, int(math.log2(patch_size)) - 2)

        self.upscale = nn.Sequential(
            *[ScaleBlock(embed_dim) for _ in range(num_upscale)],
        )

    def forward(self, x: torch.Tensor, patch_start_idx: int, h: int, w:int):
        q = x[:, :self.num_q, :]

        class_logits = self.class_head(q)

        x = x[:, patch_start_idx:, :]
        x = x.transpose(1, 2).reshape(x.shape[0], -1, h, w)

        mask_logits = torch.einsum(
            "bqc, bchw -> bqhw", self.mask_head(q), self.upscale(x)
        )

        return mask_logits, class_logits
