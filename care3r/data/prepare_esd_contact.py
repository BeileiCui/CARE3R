"""Generate the perpendicular-distance sidecars used by contact-aware training."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

FOCAL = 808.77661877703235
PRINCIPAL = np.array([353.87606811523438, 650.36447143554688])
CALIBRATED_SHAPE = (1280, 720)


def bilinear(image, x, y):
    h, w = image.shape
    x, y = np.clip(x, 0, w - 1.001), np.clip(y, 0, h - 1.001)
    ix, iy = int(x), int(y)
    a, b = x - ix, y - iy
    return float(image[iy, ix] * (1-a) * (1-b) + image[iy, ix+1] * a * (1-b)
                 + image[iy+1, ix] * (1-a) * b + image[iy+1, ix+1] * a * b)


def unproject(x, y, depth):
    cx, cy = PRINCIPAL
    return np.array([(x-cx)/FOCAL*depth, (y-cy)/FOCAL*depth, depth])


def distance_targets(annotation, depth=None, labels=None, *, frame=None):
    """Fit a local tissue plane and triangulate valid hover targets."""
    g = annotation
    size = len(g["tissue_mask"])
    result = {
        "frame": frame if frame is not None else g["frame"],
        "d_perp_mm": [None] * size,
        "d_perp_valid": [0] * size,
        "d_perp_frame": None,
        "n_used": 0,
    }
    idx = [i for i in range(size) if g["d_side_valid"][i] and g["tissue_uv_left"][i][0] >= 0]
    if g["contact_state"] != 0 or not g["tip_valid"] or not idx:
        return result
    if depth is None or labels is None or depth.shape != CALIBRATED_SHAPE or labels.shape != depth.shape:
        raise ValueError("Expected depth and labels on the calibrated 1280 × 720 primary image grid")
    instrument = np.isin(labels, (1, 2)).astype(np.float64)
    tip = np.asarray(g["tip_uv_left"])
    angles = np.linspace(0, 2*np.pi, 16, endpoint=False)
    offsets = np.stack([np.cos(angles), np.sin(angles)], axis=-1)
    ring = []
    for x, y in np.concatenate([tip + offsets * radius * 720 for radius in (0.03, 0.08)]):
        if 0 <= x < 720 and 0 <= y < 1280 and bilinear(instrument, x, y) < 1e-3:
            z = bilinear(depth, x, y)
            if z > 0:
                ring.append(unproject(x, y, z))
    if len(ring) < 6:
        return result
    samples = np.asarray(ring)
    center = samples.mean(axis=0)
    _, _, vt = np.linalg.svd(samples - center)
    normal = vt[-1]
    if normal[2] > 0:
        normal = -normal
    ray = unproject(*tip, 1.0)
    ray /= np.linalg.norm(ray)
    rn = ray @ normal
    if abs(rn) < 1e-6:
        return result
    intersection = ((center @ normal) / rn) * ray
    used, weights = [], []
    for i in idx:
        x, y = g["tissue_uv_left"][i]
        z = bilinear(depth, x, y)
        if z <= 0:
            continue
        segment = unproject(x, y, z) - intersection
        length = np.linalg.norm(segment)
        if length < 1e-6:
            continue
        cosine = float((-ray) @ segment / length)
        distance = g["d_side_mm"][i]
        discriminant = distance*distance - length*length*(1.0-cosine*cosine)
        if discriminant <= 0:
            continue
        offset = length*cosine + np.sqrt(discriminant)
        if offset <= 0:
            continue
        target = float(offset * abs(rn))
        kappa = distance/max(np.sqrt(discriminant), 1e-6)
        result["d_perp_mm"][i] = target
        result["d_perp_valid"][i] = 1
        used.append(target)
        weights.append(1.0/max(kappa*kappa, 1e-6))
    if used:
        order = np.argsort(used)
        sorted_values, sorted_weights = np.asarray(used)[order], np.asarray(weights)[order]
        cumulative = np.cumsum(sorted_weights) / sorted_weights.sum()
        result["d_perp_frame"] = float(sorted_values[np.searchsorted(cumulative, 0.5)])
        result["n_used"] = len(used)
    return result


def generate(root, output):
    with (root / "metadata.csv").open(newline="", encoding="utf-8-sig") as handle:
        rows = {row["clip_id"]: row for row in csv.DictReader(handle)}
    train = set((root / "splits/train.txt").read_text().split())
    validation = set((root / "splits/validation.txt").read_text().split())
    if not train or train & validation or set(rows) != train | validation:
        raise ValueError("ESD-Contact metadata and split lists disagree")
    for clip_id in sorted(train):
        if rows[clip_id]["split"] != "training":
            raise ValueError(f"Unexpected training clip in manifest: {clip_id}")
        if rows[clip_id]["use_contact_supervision"] != "1":
            continue
        clip = root / "clips" / clip_id
        destination = output / clip_id
        annotation_paths = sorted((clip / "annotations/contact_gt").glob("*.json"))
        if len(annotation_paths) != int(rows[clip_id]["frames"]):
            raise ValueError(f"Incomplete annotations for {clip_id}")
        destination.mkdir(parents=True, exist_ok=True)
        for path in annotation_paths:
            frame = path.stem
            g = json.loads(path.read_text())
            depth = labels = None
            if g["contact_state"] == 0 and g["tip_valid"] and any(g["d_side_valid"]):
                depth_encoded = cv2.imread(str(clip / "depth" / (frame + ".png")), cv2.IMREAD_UNCHANGED)
                labels = cv2.imread(str(clip / "annotations/class_labels" / (frame + ".png")), cv2.IMREAD_UNCHANGED)
                if depth_encoded is None or depth_encoded.dtype != np.uint16 or labels is None:
                    raise ValueError(f"Missing or invalid reference at {clip_id}/{frame}")
                depth = depth_encoded.astype(np.float64) / 65535.0 * 100.0
            result = distance_targets(g, depth, labels, frame=frame)
            target = destination / path.name
            temp = target.with_suffix(".tmp")
            temp.write_text(json.dumps(result, allow_nan=False) + "\n")
            temp.replace(target)
        print(f"{clip_id}: prepared {len(annotation_paths)} frames")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output", type=Path, help="Defaults to <dataset>/training_targets")
    args = parser.parse_args(argv)
    generate(args.dataset, args.output or args.dataset / "training_targets")


if __name__ == "__main__":
    main()
