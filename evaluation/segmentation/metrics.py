"""Shared segmentation metrics for CARE3R and external baselines."""

import numpy as np


PROTOCOL_VERSION = "segmentation_ignore255_v2"


class SegMetrics:
    """Pool pixel counts, excluding ignored GT pixels from every class."""

    def __init__(self, eval_classes=(0, 1), ignore_index=255):
        self.eval_classes = list(eval_classes)
        self.ignore_index = ignore_index
        self.tp = {c: 0 for c in self.eval_classes}
        self.fp = {c: 0 for c in self.eval_classes}
        self.fn = {c: 0 for c in self.eval_classes}
        self.n_images = 0

    def update(self, pred, gt):
        pred, gt = np.asarray(pred), np.asarray(gt)
        if pred.shape != gt.shape:
            raise ValueError(f"Prediction/GT shape mismatch: {pred.shape} vs {gt.shape}")
        valid = gt != self.ignore_index
        self.n_images += 1
        for c in self.eval_classes:
            p = (pred == c) & valid
            g = (gt == c) & valid
            self.tp[c] += int((p & g).sum())
            self.fp[c] += int((p & ~g).sum())
            self.fn[c] += int((~p & g).sum())

    def compute(self):
        results = {}
        ious, dices = [], []
        for c in self.eval_classes:
            tp, fp, fn = self.tp[c], self.fp[c], self.fn[c]
            union, denominator = tp + fp + fn, 2 * tp + fp + fn
            iou = tp / union if union else float("nan")
            dice = 2 * tp / denominator if denominator else float("nan")
            results[f"IoU_cls{c}"] = iou
            results[f"Dice_cls{c}"] = dice
            if not np.isnan(iou):
                ious.append(iou)
            if not np.isnan(dice):
                dices.append(dice)
        results["mIoU"] = float(np.mean(ious)) if ious else float("nan")
        results["mDice"] = float(np.mean(dices)) if dices else float("nan")
        results["n_images"] = self.n_images
        return results
