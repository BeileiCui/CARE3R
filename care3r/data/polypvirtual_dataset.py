from care3r.data.base.base_dataset import BaseDataset
import os
import numpy as np
import os.path as osp
import pandas as pd
from PIL import Image
from care3r.data.base.transforms import *
from scipy.spatial.transform import Rotation as R


# Unity left-handed → right-handed coordinate flip (flip Y axis)
_TM = np.diag([1.0, -1.0, 1.0, 1.0])


def _build_c2w(tx, ty, tz, rx, ry, rz, rw):
    """Convert Unity world-pose (position + quaternion xyzw) to a right-handed 4×4 c2w."""
    rot = R.from_quat([rx, ry, rz, rw]).as_matrix()
    c2w = np.eye(4, dtype=np.float64)
    c2w[:3, :3] = rot
    c2w[:3, 3] = [tx, ty, tz]
    return _TM @ c2w @ _TM


class PolypVirtualDataset(BaseDataset):
    """
    Dataloader for the PolypSense3D Virtual Dataset — depth_estimation subset.

    Data root should point to the `depth_estimation/` directory, e.g.:
        PolypSense3D/
        Virtual-Dataset-For-PolypSense3D/
        Virtual Dataset For PolypSense3D/
        depth_estimation

    The 8,241-frame single sequence is split into non-overlapping temporal clips
    of `clip_len` frames.  Each clip is treated as one "scene" so that sampled
    frames are always temporally close to each other.

    Depth: RGBA uint8 PNG (AOV Image Sequence Recorder).
           R channel encodes Unity's reversed z-buffer value in [0,1] (scaled to 0-255):
             depth_encoded = (f - z_w)*n / ((f-n)*z_w),  n=0.01 m, f=1.0 m
                           (depth_encoded=1 → near=10 mm, depth_encoded=0 → far=1000 mm)
           Invert to metric depth:
             z_w (m) = f*n / (depth_encoded*(f-n) + n)
             depth_mm = z_w * 1000   (range ~10–1000 mm in practice ~10–200 mm)
    Poses: NOT USED since 2026-09-24 -- every view gets an identity pose and the dataset is
           excluded from CameraLoss (datasets.__NO_CAMERA_LOSS_DATASETS__), because the CSV's
           orientation is constant while the frames rotate.  The claim below that
           1 unit = 1 mm is also unverified (the whole trajectory is 1.6 units long).
           Unity world-frame quaternion CSV, translation in Unity units (1 unit = 1 mm).
           Converted to right-handed c2w (flip Y).  Relative to clip's first frame.
    z_far: 1000 mm  (1 m far clip plane)
    """

    def __init__(
        self,
        data_root=None,
        clip_len: int = 200,
        max_distance: int = 30,
        verbose: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)

        assert data_root is not None, 'data_root must be provided'
        self.dataset_label = 'PolypVirtual'
        self.data_root = data_root
        self.max_distance = max_distance
        self.verbose = verbose

        # ── Camera intrinsics ────────────────────────────────────────────────
        # camera.txt: "fx 0 cx 0 fy cy 0 0 1"  (space-separated, 320×320)
        cam_path = osp.join(data_root, 'camera.txt')
        vals = list(map(float, open(cam_path).read().split()))
        self.intrinsic = np.array(vals, dtype=np.float32).reshape(3, 3)

        # ── Load all poses ───────────────────────────────────────────────────
        pose_path = osp.join(data_root, 'position_rotation.csv')
        df = pd.read_csv(pose_path)            # columns: tX,tY,tZ,rX,rY,rZ,rW,time(s)
        n_total = len(df)

        self._c2w_world = np.stack([
            _build_c2w(row.tX, row.tY, row.tZ, row.rX, row.rY, row.rZ, row.rW)
            for _, row in df.iterrows()
        ]).astype(np.float32)                   # [N, 4, 4]

        # ── Split into non-overlapping clips ─────────────────────────────────
        starts = list(range(0, n_total, clip_len))
        all_clips = [(s, min(s + clip_len, n_total)) for s in starts]
        # drop any clip that is too short to sample frame_num frames
        all_clips = [(s, e) for s, e in all_clips if (e - s) >= max(2, self.frame_num)]

        # Train / test split: last 5 clips held out for test
        n_test = 5
        if self.mode == 'train':
            self.clips = all_clips[:-n_test] if len(all_clips) > n_test else all_clips
        else:
            self.clips = all_clips[-n_test:] if len(all_clips) > n_test else all_clips

        print(
            f'[{self.dataset_label}] mode={self.mode}  clips={len(self.clips)}  '
            f'frames_per_clip={clip_len}  total_frames={n_total}',
            flush=True,
        )

    # ── Dataset length ────────────────────────────────────────────────────────

    def __len__(self):
        return len(self.clips)

    # ── Core sampling ─────────────────────────────────────────────────────────

    def _get_views(self, index, resolution, rng):
        start, end = self.clips[index]
        num_imgs = end - start         # frames in this clip
        # local indices within clip [0, num_imgs)
        valid_idxs = list(range(num_imgs))

        # ── Windowed frame sampling (same logic as C3VD / SCARED) ────────────
        if self.frame_num > 16 and rng.random() < self.random_sample_thres:
            should_replace = num_imgs < self.frame_num
            local_idxs = list(rng.choice(valid_idxs, size=self.frame_num, replace=should_replace))
        else:
            anchor = rng.integers(0, num_imgs)
            max_dist = int(self.max_distance / 8 * self.frame_num)
            win_start = max(0, anchor - max_dist)
            win_end   = min(num_imgs - 1, win_start + 2 * max_dist)
            win_start = max(0, win_end - 2 * max_dist)
            window = np.arange(win_start, win_end + 1)

            if rng.random() < 0.5:
                should_replace = len(window) < self.frame_num - 1
                others = list(rng.choice(window, self.frame_num - 1, replace=should_replace))
                local_idxs = [anchor] + others
            else:
                n_others = self.frame_num - 1
                pool = sorted(window.tolist())
                should_replace = len(pool) < n_others
                if not should_replace and len(pool) >= n_others:
                    strata = np.array_split(pool, n_others + 1)
                    others = [
                        int(rng.choice(s)) for s in strata
                        if len(s) > 0 and anchor not in s
                    ]
                    # pad if stratified sampling yielded too few
                    while len(others) < n_others:
                        others.append(int(rng.choice(pool)))
                    others = others[:n_others]
                else:
                    others = list(rng.choice(pool, n_others, replace=True))
                local_idxs = [anchor] + others

        # global frame indices
        global_idxs = [start + li for li in local_idxs]

        avg_idxs_diff = (max(global_idxs) - min(global_idxs)) / self.frame_num
        if avg_idxs_diff < 4:
            global_idxs = sorted(global_idxs)

        self.this_views_info = dict(clip=index, global_idxs=global_idxs)

        # ── Poses: IDENTITY, not the CSV (2026-09-24) ─────────────────────────
        # The Unity pose CSV records a constant orientation (99.2% of consecutive
        # quaternions bit-identical) while the frames rotate, so no convention makes
        # depth + pose consistent.  Identity keeps every frame in its own camera for
        # prepare_gt's norm_factor, and datasets.__NO_CAMERA_LOSS_DATASETS__ keeps it
        # out of CameraLoss.  self._c2w_world is still loaded, for diagnostics only.

        # ── Build views ───────────────────────────────────────────────────────
        intrinsic = self.intrinsic.copy()
        views = []
        for gidx in global_idxs:
            impath    = osp.join(self.data_root, 'images',  f'image_{gidx:04d}.jpg')
            depthpath = osp.join(self.data_root, 'depths', f'aov_image_{gidx:04d}.png')

            camera_pose = np.eye(4, dtype=np.float32)       # see "Poses: IDENTITY" above

            assert np.isfinite(camera_pose).all(), f'Infinite in camera_pose at frame {gidx}'
            assert not np.isnan(camera_pose).any(), f'NaN in camera_pose at frame {gidx}'

            # RGB
            rgb_image = np.array(Image.open(impath))[..., :3]

            # Depth: RGBA uint8 PNG, R channel = Unity reversed z-buffer in [0,255]
            # depth_encoded = R/255 = (f-z_w)*n / ((f-n)*z_w),  n=0.01m, f=1.0m
            # Invert: z_w = f*n / (depth_encoded*(f-n) + n)
            depth_r = np.array(Image.open(depthpath))[..., 0].astype(np.float32)
            depth_encoded = depth_r / 255.0
            _n, _f = 0.01, 1.0
            z_w = (_f * _n) / (depth_encoded * (_f - _n) + _n)   # metres
            depthmap = z_w * 1000.0                                # mm

            tissue_mask = np.zeros_like(depthmap)
            tissue_mask[depthmap > 0] = 1.0

            rgb_image, intrinsic_, depthmap, tissue_mask = self._crop_resize_if_necessary(
                rgb_image, intrinsic.copy(), resolution,
                rng=rng, info=impath, depthmap=depthmap, mask=tissue_mask,
            )

            views.append(dict(
                img=rgb_image,
                depthmap=depthmap,
                tissue_mask=tissue_mask,
                camera_pose=camera_pose,
                camera_intrinsics=intrinsic_.astype(np.float32),
                dataset=self.dataset_label,
                label=index,
                instance=str(gidx),
                avg_idxs_diff=avg_idxs_diff,
            ))

        return views


# ── Quick smoke-test ──────────────────────────────────────────────────────────
