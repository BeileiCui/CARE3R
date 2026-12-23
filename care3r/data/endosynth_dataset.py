from care3r.data.base.base_dataset import BaseDataset
import os
import cv2
import numpy as np
import os.path as osp
from PIL import Image
from care3r.data.base.transforms import *

# Unified taxonomy class ID for all instrument parts.
# EndoSynth seg labels 1-6 (different instrument sub-parts) are all merged
# into class 1 (instrument, new unified taxonomy).
ENDOSYNTH_INSTRUMENT_CLASS_ID = 1


class EndoSynthDataset(BaseDataset):
    """
    EndoSynth – single-frame synthetic endoscopy dataset.

    Directory layout::

        data_root/
          samples/       ← .npz files: 'rgb' (H,W,3 uint8), 'depth' (H,W float16),
                                        'seg'  (H,W uint8)
          samples_rgb/   ← .png copies of rgb (not used; rgb is read from .npz)

    The native resolution is 1920×1080; images are downscaled to 1024×640
    before cropping.

    Depth is stored as float16 metres in the .npz file (range ~0.04 – 0.23 m)
    and is converted to millimetres (×1000) on load to match C3VD/C3VDv2.

    Segmentation labels
    -------------------
    0 : background
    1–6 : instrument sub-parts (Forcep, Knife, transmission, wrist, …)
          → all merged into class 1 (instrument, unified taxonomy)

    Because EndoSynth contains individual images (no temporal sequence) this
    dataset replicates the same image ``frame_num`` times with independent
    spatial augmentations each time to simulate multi-frame input.

    The camera pose is set to identity (depth is already in camera coordinates)
    so that ``depthmap_to_absolute_camera_coordinates`` returns local 3-D points.
    """

    # Working resolution after the initial downscale (before crop/resize).
    _W, _H = 1024, 640

    def __init__(
        self,
        data_root: str = None,
        verbose: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        assert data_root is not None, "data_root must be provided"

        self.verbose = verbose
        self.dataset_label = 'EndoSynth'
        self.data_root = data_root

        self.samples_dir = osp.join(data_root, 'samples')
        self.sample_names = sorted(
            osp.splitext(f)[0]
            for f in os.listdir(self.samples_dir)
            if f.endswith('.npz')
        )

        # Intrinsics calibrated for the EndoSynth camera at 1024×640.
        # Normalised focal lengths: fx_norm≈0.66, fy_norm≈1.15.
        W, H = self._W, self._H
        self.intrinsic = np.array(
            [[0.66 * W, 0.0,       0.5 * W],
             [0.0,       1.15 * H, 0.5 * H],
             [0.0,       0.0,       1.0]],
            dtype=np.float32,
        )

        print(
            f'[EndoSynth] Found {len(self.sample_names)} images in {data_root}',
            flush=True,
        )

    # ------------------------------------------------------------------
    def __len__(self):
        return len(self.sample_names)

    # ------------------------------------------------------------------
    def _get_views(self, index, resolution, rng):
        name = self.sample_names[index]
        npz_path = osp.join(self.samples_dir, name + '.npz')
        sample = np.load(npz_path)

        # ── Load & downscale from native 1920×1080 to 1024×640 ──────────
        rgb_base = np.array(
            Image.fromarray(sample['rgb']).resize(
                (self._W, self._H), Image.LANCZOS
            )
        )  # (H, W, 3) uint8

        depth_base = cv2.resize(
            sample['depth'].astype(np.float32),
            (self._W, self._H),
            interpolation=cv2.INTER_NEAREST,
        ) * 1000.0  # (H, W) float32, millimetres (raw is metres)

        seg_base = cv2.resize(
            sample['seg'],
            (self._W, self._H),
            interpolation=cv2.INTER_NEAREST,
        ).astype(np.uint8)  # (H, W) uint8

        # ── Map all instrument sub-labels (1-6) → class 1 ───────────────
        seg_base = np.where(
            seg_base > 0, ENDOSYNTH_INSTRUMENT_CLASS_ID, 0
        ).astype(np.uint8)

        # Identity pose: pts3d are expressed in camera coordinates.
        camera_pose = np.eye(4, dtype=np.float32)

        # ── Build frame_num independent augmented views ──────────────────
        views = []
        for _ in range(self.frame_num):
            rgb_aug, intrinsic_, depth_aug, seg_aug = \
                self._crop_resize_if_necessary(
                    rgb_base.copy(),
                    self.intrinsic.copy(),
                    resolution,
                    rng=rng,
                    info=npz_path,
                    depthmap=depth_base.copy(),
                    mask=seg_base.copy(),
                )

            if not isinstance(seg_aug, np.ndarray):
                seg_aug = np.array(seg_aug)

            # Build per-class binary masks.
            label_unique = np.unique(seg_aug)
            segmap_sep = np.stack(
                [(seg_aug == lbl) for lbl in label_unique], axis=0
            ).astype(bool)  # (C, H, W)

            # Remap raw label values to unified class IDs:
            #   0 → 0  (background)
            #   1 → 1  (instrument, unified taxonomy)
            seglabel_sep = label_unique.astype(np.int64)

            H_out, W_out = seg_aug.shape[:2] if isinstance(seg_aug, np.ndarray) else (seg_aug.size[1], seg_aug.size[0])
            views.append(dict(
                img=rgb_aug,
                depthmap=depth_aug.astype(np.float32),
                camera_pose=camera_pose,
                camera_intrinsics=intrinsic_.astype(np.float32),
                segmask=segmap_sep,
                segclass=seglabel_sep,
                ignore_mask=np.zeros((H_out, W_out), dtype=np.bool_),
                dataset=self.dataset_label,
                label=name,
                instance=name,
            ))

        return views


# ---------------------------------------------------------------------------
# Quick sanity check
# ---------------------------------------------------------------------------
