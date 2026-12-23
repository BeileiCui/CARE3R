# ---------------------------------------------------------------
# © 2025 Mobile Perception Systems Lab at TU/e. All rights reserved.
# Licensed under the MIT License.
#
# Portions of this file are adapted from the Hugging Face Transformers library,
# specifically from the Mask2Former loss implementation, which itself is based on
# Mask2Former and DETR by Facebook, Inc. and its affiliates.
# Used under the Apache 2.0 License.
# ---------------------------------------------------------------


from typing import List, Optional
import torch.distributed as dist
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.models.mask2former.modeling_mask2former import (
    Mask2FormerLoss,
    Mask2FormerHungarianMatcher,
    sample_point,
    pair_wise_sigmoid_cross_entropy_loss,
    pair_wise_dice_loss,
)
from scipy.optimize import linear_sum_assignment


class MaskClassificationLoss(Mask2FormerLoss):
    def __init__(
        self,
        num_labels: int,
        num_points: int = 12544,
        oversample_ratio: float = 3.0,
        importance_sample_ratio: float = 0.75,
        mask_coefficient: float = 5.0,
        dice_coefficient: float = 5.0,
        class_coefficient: float = 2.0,
        no_object_coefficient: float = 0.1,
    ):
        nn.Module.__init__(self)
        self.num_labels = num_labels
        self.num_points = num_points
        self.oversample_ratio = oversample_ratio
        self.importance_sample_ratio = importance_sample_ratio
        self.mask_coefficient = mask_coefficient
        self.dice_coefficient = dice_coefficient
        self.class_coefficient = class_coefficient
        self.eos_coef = no_object_coefficient
        empty_weight = torch.ones(self.num_labels + 1)
        empty_weight[-1] = self.eos_coef
        self.register_buffer("empty_weight", empty_weight)

        self.matcher = Mask2FormerHungarianMatcher(
            num_points=num_points,
            cost_mask=mask_coefficient,
            cost_dice=dice_coefficient,
            cost_class=class_coefficient,
        )

    @torch.compiler.disable
    def forward(self, pred, gt):
        batch_ids = gt['batch_idxs']
        if len(batch_ids) <= 0:
            masks_loss = {
            "loss_mask": pred["mask_logits"].mean() * 0.0,
            "loss_dice": pred["mask_logits"].mean() * 0.0,
            }
            classes_loss = {
            "loss_cross_entropy": pred["class_logits"].mean() * 0.0,
            }
        else:
            masks_queries_logits = torch.index_select(pred["mask_logits"], dim=0, index=batch_ids)
            class_queries_logits = torch.index_select(pred["class_logits"], dim=0, index=batch_ids)

            B, N, num_q, h, w = masks_queries_logits.shape
            _, _, num_q, num_class = class_queries_logits.shape
            # ORDERING FIX (2026-09-02).  The GT lists are built in prepare_gt as
            #   `for view in gt for i in idx_seg`  -> FRAME-major, index = n*B + b,
            # whereas `.view(B*N, ...)` on a [B, N, ...] tensor is BATCH-major,
            # index = b*N + n.  Those agree ONLY when B == 1 or N == 1.
            # `batch_size = floor(max_img_per_gpu / N)` makes B > 1 imply N == 1 at
            # max_img_per_gpu = 2, so the mismatch was UNREACHABLE there and every
            # result produced at mig=2 is unaffected.  It fires SILENTLY at mig >= 4
            # ((B,N)=(2,2)): no error, just frame A's predicted masks scored against
            # frame B's GT.  Permute to frame-major explicitly instead of relying on
            # reshape.  This is a bit-identical no-op whenever B == 1 or N == 1.
            # NB masks are 5-D and classes are 4-D -> different permutation orders.
            masks_queries_logits = masks_queries_logits.permute(1, 0, 2, 3, 4).reshape(N*B, num_q, h, w)
            class_queries_logits = class_queries_logits.permute(1, 0, 2, 3).reshape(N*B, num_q, num_class)
            masks_gt = gt["segmask"]
            class_gt = gt["segclass"]

            mask_labels = [
                target.to(masks_queries_logits.dtype) for target in masks_gt
            ]  # list of (C, H, W) float tensors
            class_labels = [target.long() for target in class_gt]

            ignore_masks = gt.get("ignore_masks")
            if ignore_masks is not None and any(bool(x.any()) for x in ignore_masks):
                masks_loss, classes_loss = self.loss_with_ignore(
                    masks_queries_logits, class_queries_logits,
                    mask_labels, class_labels, ignore_masks,
                )
            else:
                # Preserve the original point sampling when there are no ignored pixels.
                indices = self.matcher(
                    masks_queries_logits=masks_queries_logits,
                    mask_labels=mask_labels,
                    class_queries_logits=class_queries_logits,
                    class_labels=class_labels,
                )
                masks_loss = self.loss_masks(masks_queries_logits, mask_labels, indices)
                classes_loss = self.loss_labels(class_queries_logits, class_labels, indices)
        total_loss = masks_loss["loss_mask"] + masks_loss["loss_dice"] + 1.0 * classes_loss["loss_cross_entropy"]

        return total_loss, dict(mask_loss=masks_loss["loss_mask"], dice_loss=masks_loss["loss_dice"], class_loss=classes_loss["loss_cross_entropy"])

    @staticmethod
    def valid_coordinates(valid, count, batches=1):
        """Sample valid GT pixel centers, so ignored labels never enter interpolation.

        Predictions can have a different resolution and are bilinearly sampled at
        these coordinates, as in Mask2Former. Validity is defined on the GT grid.
        """
        pixels = valid.nonzero(as_tuple=False)
        if not len(pixels):
            raise ValueError("Cannot sample a fully ignored frame")
        selected = pixels[torch.randint(len(pixels), (batches, count), device=valid.device)]
        height, width = valid.shape
        return torch.stack(((selected[..., 1] + 0.5) / width,
                            (selected[..., 0] + 0.5) / height), dim=-1)

    @torch.no_grad()
    def match_valid(self, masks, classes, targets, labels, valid):
        coordinates = self.valid_coordinates(valid, self.num_points)
        pred_points = sample_point(masks[:, None].float(), coordinates.expand(len(masks), -1, -1),
                                   mode="nearest" if masks.shape[-2:] == valid.shape else "bilinear",
                                   align_corners=False).squeeze(1)
        target_points = sample_point(targets[:, None].float(), coordinates.expand(len(targets), -1, -1),
                                     mode="nearest", align_corners=False).squeeze(1)
        costs = (self.mask_coefficient * pair_wise_sigmoid_cross_entropy_loss(pred_points, target_points)
                 + self.dice_coefficient * pair_wise_dice_loss(pred_points, target_points)
                 - self.class_coefficient * classes.float().softmax(-1)[:, labels])
        src, dst = linear_sum_assignment(torch.nan_to_num(costs, nan=0.0, posinf=1e10, neginf=-1e10).cpu())
        return torch.as_tensor(src, dtype=torch.long), torch.as_tensor(dst, dtype=torch.long)

    def point_losses_valid(self, masks, targets, valid):
        """Uncertainty sampling, BCE and Dice exclusively on valid GT pixels."""
        count = len(masks)
        if not count:
            zero = masks.sum() * 0.0
            return zero, zero
        pred_mode = "nearest" if masks.shape[-2:] == valid.shape else "bilinear"
        with torch.no_grad():
            candidates = self.valid_coordinates(valid, int(self.num_points * self.oversample_ratio), count)
            candidate_logits = sample_point(masks[:, None].float(), candidates, mode=pred_mode, align_corners=False)[:, 0]
            n_uncertain = int(self.importance_sample_ratio * self.num_points)
            chosen = (-candidate_logits.abs()).topk(n_uncertain, dim=1).indices
            uncertain = candidates.gather(1, chosen[..., None].expand(-1, -1, 2))
            random = self.valid_coordinates(valid, self.num_points - n_uncertain, count)
            coordinates = torch.cat([uncertain, random], dim=1)
            target_points = sample_point(targets[:, None].float(), coordinates, mode="nearest", align_corners=False)[:, 0]
        logits = sample_point(masks[:, None].float(), coordinates, mode=pred_mode, align_corners=False)[:, 0]
        bce = F.binary_cross_entropy_with_logits(logits, target_points, reduction="none").mean(1).sum()
        probs = logits.sigmoid()
        dice = (1 - (2 * (probs * target_points).sum(1) + 1) /
                (probs.sum(1) + target_points.sum(1) + 1)).sum()
        return bce, dice

    def loss_with_ignore(self, masks, classes, targets, labels, ignores):
        if not (len(targets) == len(labels) == len(ignores) == len(masks)):
            raise ValueError("Mask, label and ignore lists must share frame-major ordering and length")
        bce = masks.sum() * 0.0
        dice = masks.sum() * 0.0
        active, active_labels, indices = [], [], []
        n_matched = 0
        for frame, (target, label, ignore) in enumerate(zip(targets, labels, ignores)):
            ignore = ignore.to(device=masks.device, dtype=torch.bool)
            if ignore.shape != target.shape[-2:]:
                ignore = F.interpolate(ignore[None, None].float(), target.shape[-2:], mode="nearest")[0, 0].bool()
            valid = ~ignore
            if not bool(valid.any()):
                # An unannotated frame must not supervise the no-object class either.
                continue
            if bool(ignore.any()):
                present = (target.bool() & valid[None]).flatten(1).any(1)
                target, label = target[present], label[present]
                if len(label):
                    matched = self.match_valid(masks[frame], classes[frame], target, label, valid)
                    mask_bce, mask_dice = self.point_losses_valid(
                        masks[frame][matched[0]], target[matched[1]], valid)
                else:
                    empty = torch.empty(0, dtype=torch.long)
                    matched = (empty, empty)
                    mask_bce = mask_dice = masks[frame].sum() * 0.0
            else:
                matched = self.matcher(masks[frame:frame+1], classes[frame:frame+1], [target], [label])[0]
                if len(matched[0]):
                    original = self.loss_masks(masks[frame:frame+1], [target], [matched])
                    mask_bce = original["loss_mask"] * len(matched[0])
                    mask_dice = original["loss_dice"] * len(matched[0])
                else:
                    mask_bce = mask_dice = masks[frame].sum() * 0.0
            bce, dice = bce + mask_bce, dice + mask_dice
            n_matched += len(matched[0])
            active.append(frame)
            active_labels.append(label)
            indices.append(matched)
        classes_loss = (self.loss_labels(classes[active], active_labels, indices) if active else
                        {"loss_cross_entropy": classes.sum() * 0.0})
        return {"loss_mask": bce / max(n_matched, 1), "loss_dice": dice / max(n_matched, 1)}, classes_loss

    def loss_masks(self, masks_queries_logits, mask_labels, indices):
        loss_masks = super().loss_masks(masks_queries_logits, mask_labels, indices, 1)

        num_masks = sum(len(tgt) for (_, tgt) in indices)
        num_masks_tensor = torch.as_tensor(
            num_masks, dtype=torch.float, device=masks_queries_logits.device
        )
        num_masks = torch.clamp(num_masks_tensor, min=1)

        for key in loss_masks.keys():
            loss_masks[key] = loss_masks[key] / num_masks

        return loss_masks
