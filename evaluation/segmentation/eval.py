"""
Quantitative segmentation evaluation for Pi3 on surgical endoscopy datasets.

Supports two GT formats (controlled by data config `gt_type`):
  - single_label    : single class-label PNG per frame (raw labels → Pi3 classes via label_remap)
  - binary_per_class: individual images, per-class binary masks (0/255 each)

Metrics computed per dataset:
  - Per-class IoU and Dice
  - mIoU / mDice over `eval_classes`

Workflow:
  1. Run segmentation/infer.py first to generate prediction .npy files.
  2. Run this script to compare predictions against GT.
"""

import os
import os.path as osp
import glob
import numpy as np
import cv2
import logging
import hydra
import csv
import hashlib
import json
import shutil
from pathlib import Path

from tqdm import tqdm
from omegaconf import DictConfig, ListConfig

from evaluation.utils.files import get_all_sequences, list_imgs_a_sequence
from evaluation.utils.messages import set_default_arg
from evaluation.segmentation.metrics import PROTOCOL_VERSION, SegMetrics


# ---------------------------------------------------------------------------
# GT loaders
# ---------------------------------------------------------------------------

def _build_label_remap(remap_cfg) -> dict:
    """Convert [[src, dst], ...] config list to a dict."""
    return {int(src): int(dst) for src, dst in remap_cfg}


def load_gt_single_label(label_path: str, label_remap: dict) -> np.ndarray:
    """Load a single-channel label PNG and remap values to the model's class IDs."""
    gt = np.array(cv2.imread(label_path, cv2.IMREAD_GRAYSCALE), dtype=np.int32)
    remapped = np.zeros_like(gt)
    for src, dst in label_remap.items():
        remapped[gt == src] = dst
    return remapped  # (H, W) with model class IDs


def load_gt_binary_per_class(image_id: str, masks_dir: str, class_map: dict) -> np.ndarray:
    """
    Build a semantic label map from per-class binary TIF masks for one image.
    Background = 0; each class mask (0/255) is applied in order (last wins on overlap).
    """
    gt = None
    for class_name, class_id in class_map.items():
        mask_path = osp.join(masks_dir, f"{image_id}_{class_name}.tif")
        if not osp.exists(mask_path):
            continue
        mask = np.array(cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE))
        if gt is None:
            gt = np.zeros(mask.shape, dtype=np.int32)
        gt[mask > 127] = class_id
    return gt  # None if no masks found (pure background image)


def save_results(path, results, protocol):
    """Publish one current row; preserve earlier records by content hash."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        digest = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
        history = path.parent / "_metric_history"
        history.mkdir(exist_ok=True)
        backup = history / f"{path.stem}.{digest}.csv"
        if not backup.exists():
            shutil.copy2(path, backup)
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results))
        writer.writeheader()
        writer.writerow(results)
    temporary.replace(path)
    path.with_suffix(".protocol.json").write_text(
        json.dumps(protocol, indent=2) + "\n"
    )

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

@hydra.main(version_base="1.2", config_path="../configs", config_name="eval")
def main(hydra_cfg: DictConfig):
    logger = logging.getLogger("segmentation-eval")
    cv2.setNumThreads(1)

    all_eval_datasets: ListConfig = hydra_cfg.eval_datasets
    all_data_info: DictConfig     = hydra_cfg.data

    for idx_dataset, dataset_name in enumerate(all_eval_datasets, start=1):
        if dataset_name not in all_data_info:
            raise ValueError(f"Unknown dataset: {dataset_name}")
        dataset_info = all_data_info[dataset_name]
        gt_type = dataset_info.get("gt_type", "single_label")

        output_root = osp.join(hydra_cfg.output_dir, dataset_name)
        eval_classes = list(dataset_info.eval_classes)
        metrics = SegMetrics(eval_classes)
        missing = []

        logger.info(
            f"[{idx_dataset}/{len(all_eval_datasets)}] Evaluating segmentation on "
            f"{dataset_name} (gt_type={gt_type}), eval_classes={eval_classes} ..."
        )

        # ── Build (image_path, pred_npy_path, gt_info) triples ──────────
        if gt_type == "single_label":
            label_remap = _build_label_remap(dataset_info.label_remap)

            if dataset_info.type == "video":
                seq_list = get_all_sequences(dataset_info)
            else:
                seq_list = [None]

            for seq in seq_list:
                img_paths = list_imgs_a_sequence(dataset_info, seq)
                pred_dir  = osp.join(output_root, seq) if seq is not None else output_root

                # derive label paths by replacing img dir prefix with label dir prefix
                img_dir_template   = dataset_info.img.path.format(seq=seq)
                label_dir_template = dataset_info.label.path.format(seq=seq)

                for img_path in tqdm(img_paths, desc=f"{dataset_name}/{seq or ''}"):
                    fname = osp.basename(img_path)
                    stem  = osp.splitext(fname)[0]
                    pred_path  = osp.join(pred_dir, stem + "seg.npy")
                    label_path = osp.join(label_dir_template, stem + "." + dataset_info.label.ext)

                    if not osp.exists(pred_path):
                        logger.warning(f"Pred not found, skipping: {pred_path}")
                        missing.append(pred_path)
                        continue
                    if not osp.exists(label_path):
                        logger.warning(f"GT label not found, skipping: {label_path}")
                        missing.append(label_path)
                        continue

                    pred = np.load(pred_path).astype(np.int32)
                    gt   = load_gt_single_label(label_path, label_remap)

                    # resize pred to GT resolution
                    if pred.shape != gt.shape:
                        pred = cv2.resize(pred.astype(np.float32), (gt.shape[1], gt.shape[0]),
                                          interpolation=cv2.INTER_NEAREST).astype(np.int32)

                    metrics.update(pred, gt)

        elif gt_type == "binary_per_class":
            # per-class binary masks (0/255 each)
            masks_dir = dataset_info.masks_dir
            class_map = {k: int(v) for k, v in dataset_info.class_map.items()}
            img_dir   = dataset_info.img.path  # no {seq} placeholder
            img_ext   = dataset_info.img.ext

            all_ids = sorted(
                osp.splitext(f)[0]
                for f in os.listdir(img_dir)
                if f.lower().endswith(f".{img_ext}")
            )

            # Apply train/test split if configured
            train_frac = float(dataset_info.get("train_frac", 0.0))
            if train_frac > 0.0:
                split_idx = int(len(all_ids) * train_frac)
                eval_ids  = all_ids[split_idx:]
                logger.info(
                    f"  Train/test split {train_frac:.0%}/{1-train_frac:.0%}: "
                    f"{split_idx} train, {len(eval_ids)} test images"
                )
            else:
                eval_ids = all_ids

            for image_id in tqdm(eval_ids, desc=dataset_name):
                pred_path = osp.join(output_root, image_id + "seg.npy")
                if not osp.exists(pred_path):
                    logger.warning(f"Pred not found, skipping: {pred_path}")
                    missing.append(pred_path)
                    continue

                pred = np.load(pred_path).astype(np.int32)
                gt   = load_gt_binary_per_class(image_id, masks_dir, class_map)
                if gt is None:
                    # pure background image – build zero GT at pred resolution
                    gt = np.zeros(pred.shape, dtype=np.int32)

                if pred.shape != gt.shape:
                    pred = cv2.resize(pred.astype(np.float32), (gt.shape[1], gt.shape[0]),
                                      interpolation=cv2.INTER_NEAREST).astype(np.int32)

                metrics.update(pred, gt)

        else:
            raise ValueError(f"Unknown gt_type: {gt_type}")

        # ── Compute and log metrics ──────────────────────────────────────
        if missing:
            raise RuntimeError(
                f"Refusing to report an incomplete {dataset_name} split: "
                f"{len(missing)} missing files; first: {missing[:5]}"
            )
        if metrics.n_images == 0:
            raise RuntimeError(f"Refusing to report an empty {dataset_name} split")
        results = metrics.compute()
        logger.info(f"{dataset_name} results ({results['n_images']} images):")
        logger.info(f"  mIoU  = {results['mIoU']:.4f}")
        logger.info(f"  mDice = {results['mDice']:.4f}")
        for c in eval_classes:
            logger.info(
                f"  class {c:2d}: IoU={results[f'IoU_cls{c}']:.4f}  "
                f"Dice={results[f'Dice_cls{c}']:.4f}"
            )

        # ── Save to CSV ──────────────────────────────────────────────────
        statistics_file = osp.join(hydra_cfg.output_dir, f"{dataset_name}-metric")
        if getattr(hydra_cfg, "save_suffix", None) is not None:
            statistics_file += f"-{hydra_cfg.save_suffix}"
        statistics_file += ".csv"
        save_results(statistics_file, results, {
            "version": PROTOCOL_VERSION,
            "dataset": dataset_name,
            "prediction_root": str(Path(output_root).resolve()),
            "ignore_index": 255,
            "eval_classes": eval_classes,
            "aggregation": "global pixel TP/FP/FN, then arithmetic mean of classes",
            "prediction_resize": "nearest to native GT resolution",
            "n_images": metrics.n_images,
            "missing_files": missing,
            "label_remap": label_remap if gt_type == "single_label" else None,
        })

    logger.info("Segmentation evaluation complete.")


if __name__ == "__main__":
    set_default_arg("evaluation", "segmentation")
    os.environ["HYDRA_FULL_ERROR"] = "1"
    main()
