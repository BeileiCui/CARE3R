"""
C3VD dataset for 3D reconstruction evaluation.

Directory layout (C3VD_EVAL_DIR):
    image/{seq}/{idx:04d}_color.png
    depth/{seq}/{idx:04d}_depth.tiff   -- uint16, depth_mm = pixel * 100 / 65535
    pose/{seq}/pose.txt                -- one c2w matrix per line (comma-separated, row-major)

GT point clouds are derived from depth maps unprojected into world coordinates
using the GT camera poses. A coverage_mesh.obj from C3VD_OBJ_DIR is stored as
metadata but not used in the default depth-based evaluation.

Intrinsics (normalised, calibrated at 640×512):
    fx_norm = 0.594,  fy_norm = 0.742
    cx_norm = 0.495,  cy_norm = 0.506
"""

import os
import os.path as osp
import numpy as np
import torch
import cv2
import torchvision.transforms as tvf

from typing import Optional, Union, List
from PIL import Image, ImageFile
from torch.utils.data import Dataset
from tqdm import tqdm

from evaluation.utils.geometry import closed_form_inverse_se3, unproject_depth_map_to_point_map
from evaluation.datasets.utils.cropping import resize_image, resize_image_depth_and_intrinsic

Image.MAX_IMAGE_PIXELS = None
ImageFile.LOAD_TRUNCATED_IMAGES = True
to_tensor = tvf.ToTensor()

# C3VD depth scaling: uint16 PNG → millimetres
_DEPTH_SCALE = 100.0 / 65535.0   # mm per uint16 count
_DEPTH_MAX_MM = 100.0             # z_far in mm (consistent with training)

# Normalised focal lengths / principal point (calibrated at 640×512)
_FX_NORM = 0.594
_FY_NORM = 0.742
_CX_NORM = 0.495
_CY_NORM = 0.506


def _read_c2w_poses(pose_file: str) -> np.ndarray:
    """
    Read pose.txt → (N, 4, 4) c2w matrices.
    Each line: 16 comma-separated floats stored in row-major order.
    """
    poses = []
    with open(pose_file) as f:
        for line in f:
            vals = [float(x) for x in line.strip().split(",")]
            c2w = np.array(vals, dtype=np.float32).reshape(4, 4)
            poses.append(c2w)
    return np.stack(poses, axis=0)  # (N, 4, 4)


def _read_depth_mm(depth_path: str) -> np.ndarray:
    """Load uint16 TIFF depth map and convert to millimetres."""
    depth_uint16 = cv2.imread(depth_path, cv2.IMREAD_ANYDEPTH).astype(np.float32)
    depth_mm = depth_uint16 * _DEPTH_SCALE
    depth_mm[depth_mm >= _DEPTH_MAX_MM] = 0.0   # mark invalid beyond z_far
    depth_mm[depth_mm < 1e-3] = 0.0             # mark near-zero invalid
    return depth_mm  # (H, W) float32, mm


class C3VDRecon(Dataset):
    """
    C3VD dataset for multi-view 3D reconstruction evaluation.

    Returns per-frame RGB images, depth-based GT world point clouds, and
    a validity mask. Compatible with mv_recon/eval.py interface.

    Args:
        C3VD_EVAL_DIR: root of the C3VD_eval split (image/, depth/, pose/)
        C3VD_OBJ_DIR:  root of the full C3VD dataset (used to locate OBJ meshes)
        load_img_size: target image width after resizing
    """

    def __init__(
        self,
        C3VD_EVAL_DIR: str,
        C3VD_OBJ_DIR: str = None,
        load_img_size: int = 518,
    ):
        self.C3VD_EVAL_DIR = C3VD_EVAL_DIR
        self.C3VD_OBJ_DIR  = C3VD_OBJ_DIR
        self.load_img_size = load_img_size

        self.sequence_list = sorted(os.listdir(osp.join(C3VD_EVAL_DIR, "image")))

        # Pre-read pose files
        self._poses = {}
        for seq in tqdm(self.sequence_list, desc="[C3VDRecon] Reading poses"):
            pose_file = osp.join(C3VD_EVAL_DIR, "pose", seq, "pose.txt")
            self._poses[seq] = _read_c2w_poses(pose_file)

        print(f"[C3VDRecon] {len(self.sequence_list)} sequences in {C3VD_EVAL_DIR}")

    def __len__(self):
        return len(self.sequence_list)

    def get_seq_framenum(
        self,
        index: Optional[int] = None,
        sequence_name: Optional[str] = None,
    ) -> int:
        if sequence_name is None:
            sequence_name = self.sequence_list[index]
        return len(self._poses[sequence_name])

    def get_data(
        self,
        index: Optional[int] = None,
        sequence_name: Optional[str] = None,
        ids: Union[List[int], np.ndarray, None] = None,
    ) -> dict:
        if sequence_name is None:
            sequence_name = self.sequence_list[index]

        n_total = len(self._poses[sequence_name])
        if ids is None:
            ids = list(range(n_total))
        elif isinstance(ids, np.ndarray):
            ids = ids.tolist()

        # --- Build intrinsic matrix at native 640×512 ---
        native_W, native_H = 640, 512
        fx = _FX_NORM * native_W
        fy = _FY_NORM * native_H
        cx = _CX_NORM * native_W
        cy = _CY_NORM * native_H
        intrinsic_native = np.array(
            [[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32
        )

        image_paths: list      = [""] * len(ids)
        images: list           = [None] * len(ids)
        depths: list           = [None] * len(ids)
        extrinsics: np.ndarray = np.zeros((len(ids), 3, 4), dtype=np.float32)
        intrinsics: np.ndarray = np.tile(intrinsic_native, (len(ids), 1, 1))

        c2w_all = self._poses[sequence_name]  # (N_total, 4, 4)
        # Convert c2w → w2c (extrinsic) using closed_form_inverse_se3
        w2c_all = closed_form_inverse_se3(c2w_all)[:, :3, :]  # (N_total, 3, 4)

        for out_idx, frame_id in enumerate(ids):
            img_path   = osp.join(self.C3VD_EVAL_DIR, "image", sequence_name,
                                  f"{frame_id:04d}_color.png")
            depth_path = osp.join(self.C3VD_EVAL_DIR, "depth", sequence_name,
                                  f"{frame_id:04d}_depth.tiff")

            rgb: Image.Image = Image.open(img_path).convert("RGB")
            depth_mm: np.ndarray = _read_depth_mm(depth_path)

            # Resize to load_img_size (width); adjust intrinsics accordingly
            rgb, depth_mm, intrinsics[out_idx] = resize_image_depth_and_intrinsic(
                image=rgb,
                depth_map=depth_mm,
                intrinsic=intrinsics[out_idx],
                output_width=self.load_img_size,
            )

            image_paths[out_idx] = img_path
            images[out_idx]      = to_tensor(rgb)
            depths[out_idx]      = depth_mm  # (H', W'), mm
            extrinsics[out_idx]  = w2c_all[frame_id]

        depths_arr = np.array(depths)  # (S, H', W')

        # Unproject to world-coordinate point clouds: (S, H', W', 3)
        pointclouds = unproject_depth_map_to_point_map(
            depth_map=depths_arr[..., None],
            intrinsics_cam=intrinsics,
            extrinsics_cam=extrinsics,
        )

        batch = {
            "seq_id":       sequence_name,
            "seq_len":      n_total,
            "ind":          torch.tensor(ids),
            "image_paths":  image_paths,
            "images":       torch.stack(images, dim=0),   # (S, 3, H', W')
            "pointclouds":  pointclouds,                  # (S, H', W', 3), mm
            "valid_mask":   depths_arr > 1e-3,            # (S, H', W')
        }

        # Optionally attach OBJ path for reference
        if self.C3VD_OBJ_DIR is not None:
            obj_path = osp.join(self.C3VD_OBJ_DIR, sequence_name, "coverage_mesh.obj")
            batch["obj_path"] = obj_path if osp.exists(obj_path) else None

        return batch
