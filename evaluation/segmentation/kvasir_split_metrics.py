#!/usr/bin/env python3
"""Re-score saved Kvasir-Instrument predictions per split.

    python segmentation/kvasir_split_metrics.py outputs/<group>/zeroshot_kvasir/kvasir_instrument

segmentation/eval.py pools TP/FP/FN over all 590 frames.  This repeats that pooled score
(the "all" row must equal the pipeline CSV) and adds the official 118-frame test split
(test.txt) plus the per-image mean instrument Dice / IoU that Kvasir-Instrument papers
report.  Writes kvasir_splits.json next to the predictions.
"""
import json
import os.path as osp
import sys

import cv2
import numpy as np

ROOT = os.path.join(os.environ.get("CARE3R_DATA_ROOT", "data"), "kvasir-instrument")


def score(pred_dir, stems):
    tp = np.zeros(2); fp = np.zeros(2); fn = np.zeros(2)
    dice_i, iou_i, missing = [], [], []
    for s in stems:
        p_path = osp.join(pred_dir, s + "seg.npy")
        if not osp.isfile(p_path):
            missing.append(s)
            continue
        gt = (cv2.imread(osp.join(ROOT, "masks", s + ".png"), cv2.IMREAD_GRAYSCALE) == 255).astype(np.int32)
        pred = np.load(p_path).astype(np.int32)
        if pred.shape != gt.shape:              # same nearest resize as segmentation/eval.py
            pred = cv2.resize(pred.astype(np.float32), (gt.shape[1], gt.shape[0]),
                              interpolation=cv2.INTER_NEAREST).astype(np.int32)
        for c in (0, 1):
            p, g = pred == c, gt == c
            tp[c] += (p & g).sum(); fp[c] += (p & ~g).sum(); fn[c] += (~p & g).sum()
        p, g = pred == 1, gt == 1
        inter, union = (p & g).sum(), (p | g).sum()
        dice_i.append(2 * inter / (p.sum() + g.sum()) if (p.sum() + g.sum()) else 1.0)
        iou_i.append(inter / union if union else 1.0)
    iou = tp / (tp + fp + fn)
    return {"n_images": len(stems) - len(missing), "missing": len(missing),
            "IoU_bg": round(float(iou[0]), 4), "IoU_instrument": round(float(iou[1]), 4),
            "mIoU": round(float(iou.mean()), 4),
            "Dice_instrument_pooled": round(float(2 * tp[1] / (2 * tp[1] + fp[1] + fn[1])), 4),
            "Dice_instrument_per_image_mean": round(float(np.mean(dice_i)), 4),
            "IoU_instrument_per_image_mean": round(float(np.mean(iou_i)), 4)}


def main():
    pred_dir = sys.argv[1]
    splits = {}
    for name in ("test", "train"):
        with open(osp.join(ROOT, f"{name}.txt")) as f:
            splits[name] = [ln.strip() for ln in f if ln.strip()]
    splits["all"] = splits["test"] + splits["train"]
    out = {name: score(pred_dir, stems) for name, stems in splits.items()}
    for name, r in out.items():
        print(f"{name:5s} " + "  ".join(f"{k}={v}" for k, v in r.items()))
    with open(osp.join(pred_dir, "kvasir_splits.json"), "w") as f:
        json.dump(out, f, indent=2)
    if any(r["missing"] for r in out.values()):
        sys.exit("missing predictions -- see the 'missing' counts above")


if __name__ == "__main__":
    main()
