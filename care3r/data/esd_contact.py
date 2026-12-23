from care3r.data.base.base_dataset import BaseDataset
import os
import os.path as osp
import json
import csv
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from care3r.data.base.transforms import *

ESD_INSTRUMENT_CLASS_ID = 1
RAW_INSTRUMENT_IDS = (1, 2)   # Forcep, Knife -> instrument
RAW_KNIFE_ID = 2
RAW_LESION_ID = 3             # Lesion -> background (2-class model has no lesion class)
RAW_INVALID_ID = 10

K_TISSUE = 24
KP_TIP_ID = 100
KP_DISK_R = 4

FS_FX = FS_FY = 808.77661877703235
FS_CX, FS_CY = 353.87606811523438, 650.36447143554688
PSEUDO_MAX_DEPTH = 100.0      # BOTH depth sources encode [0, max]mm as uint16/65535*max.


class ESDContactDataset(BaseDataset):
    """Read ESD-Contact training clips from the released archive layout.

    Only primary RGB enters the network. FoundationStereo depth and the
    generated perpendicular-distance targets provide training supervision.
    """

    def __init__(self, data_root, targets_root=None, **kwargs):
        super().__init__(**kwargs)
        root = Path(data_root)
        self.dataset_label = "ESDContact"
        self.targets_root = Path(targets_root) if targets_root else root / "training_targets"
        self.depth_dir = "depth"
        with (root / "metadata.csv").open(newline="", encoding="utf-8-sig") as handle:
            rows = {r["clip_id"]: r for r in csv.DictReader(handle)}
        train = set((root / "splits/train.txt").read_text().split())
        validation = set((root / "splits/validation.txt").read_text().split())
        if not train or train & validation or set(rows) != train | validation:
            raise ValueError("ESD-Contact metadata and split lists disagree")
        self.contact_exclude_clips = {c for c in train if rows[c]["use_contact_supervision"] == "0"}
        clips = []
        for clip_id in sorted(train):
            clip = root / "clips" / clip_id
            if rows[clip_id]["split"] != "training" or not (clip / "depth").is_dir():
                raise ValueError(f"Training clip {clip_id} is missing metric reference depth")
            frames = sorted(p.stem for p in (clip / "depth").glob("*.png"))
            if len(frames) != int(rows[clip_id]["frames"]):
                raise ValueError(f"Training clip {clip_id} has incomplete reference depth")
            if clip_id not in self.contact_exclude_clips:
                missing = [f for f in frames if not (self.targets_root / clip_id / (f + ".json")).is_file()]
                if missing:
                    raise FileNotFoundError(
                        f"Run care3r-prepare-esd for {self.targets_root}. "
                        f"Missing {len(missing)} distance targets for {clip_id}."
                    )
            clips.append((str(clip), frames))
        self.intrinsic = np.array(
            [[FS_FX, 0.0, FS_CX], [0.0, FS_FY, FS_CY], [0.0, 0.0, 1.0]], dtype=np.float32)
        self.clips = np.array(clips + [None], dtype=object)[:-1]
        print(f"[ESDContact] {len(clips)} training clips from {root}", flush=True)

    def __len__(self):
        return len(self.clips)

    def _sample_frame_idxs(self, n, rng):
        """Sample frame_num consecutive-ish indices (video clip)."""
        if n <= self.frame_num:
            return [i % n for i in range(self.frame_num)]
        span = min(n - 1, max(self.frame_num, self.frame_num * 4))
        start = rng.integers(0, max(1, n - span))
        pool = np.arange(start, min(n, start + span + 1))
        if len(pool) >= self.frame_num:
            idxs = sorted(rng.choice(pool, self.frame_num, replace=False).tolist())
        else:
            idxs = sorted(rng.choice(pool, self.frame_num, replace=True).tolist())
        return idxs

    def _load_contact_gt(self, clip_dir, frame):
        jp = osp.join(clip_dir, 'annotations', 'contact_gt', frame + '.json')
        if not osp.isfile(jp):
            return None
        return json.load(open(jp))

    def _load_dperp(self, clip_dir, frame):
        """Offline triangle-constraint sidecar (see care3r-prepare-esd)."""
        jp = osp.join(self.targets_root, osp.basename(clip_dir), frame + '.json')
        if not osp.isfile(jp):
            return None
        return json.load(open(jp))

    def _contact_excluded(self, clip_dir):
        """Is this clip barred from the contact-family losses (depth kept)?"""
        cid = osp.basename(clip_dir)
        return cid in self.contact_exclude_clips

    def _draw_kp_label(self, H, W, tip_uv, tissue_uv, tissue_mask):
        """Keypoint label image (uint16): tip disk=KP_TIP_ID, P_i disk=i (1..K)."""
        lab = np.zeros((H, W), dtype=np.uint16)
        if tip_uv is not None and tip_uv[0] >= 0:
            cv2.circle(lab, (int(round(tip_uv[0])), int(round(tip_uv[1]))), KP_DISK_R, int(KP_TIP_ID), -1)
        for i in range(K_TISSUE):
            if tissue_mask[i]:
                cv2.circle(lab, (int(round(tissue_uv[i][0])), int(round(tissue_uv[i][1]))), KP_DISK_R, int(i + 1), -1)
        return lab

    def _recover_kp(self, lab):
        """Recover post-transform pixel coords by centroid of each id."""
        tip_uv = np.array([-1.0, -1.0]); tip_valid = False
        ys, xs = np.where(lab == KP_TIP_ID)
        if len(xs):
            tip_uv = np.array([xs.mean(), ys.mean()]); tip_valid = True
        tissue_uv = np.full((K_TISSUE, 2), -1.0)
        tissue_mask = np.zeros(K_TISSUE, dtype=np.int64)
        for i in range(K_TISSUE):
            ys, xs = np.where(lab == (i + 1))
            if len(xs):
                tissue_uv[i] = [xs.mean(), ys.mean()]; tissue_mask[i] = 1
        return tip_uv, tip_valid, tissue_uv, tissue_mask

    def _get_views(self, index, resolution, rng):
        clip_dir, frames = self.clips[index]
        idxs = self._sample_frame_idxs(len(frames), rng)

        views = []
        for i in idxs:
            frame = frames[i]
            impath = osp.join(clip_dir, 'left', frame + '.png')
            dpath = osp.join(clip_dir, self.depth_dir, frame + '.png')
            cpath = osp.join(clip_dir, 'annotations', 'class_labels', frame + '.png')

            rgb = np.array(Image.open(impath).convert('RGB'))
            H0, W0 = rgb.shape[:2]

            depth = cv2.imread(dpath, cv2.IMREAD_UNCHANGED)
            depth = depth.astype(np.float32) / 65535.0 * PSEUDO_MAX_DEPTH  # mm

            if osp.isfile(cpath):
                raw = cv2.imread(cpath, cv2.IMREAD_UNCHANGED)
                seg = np.zeros_like(raw, dtype=np.uint8)
                for rid in RAW_INSTRUMENT_IDS:
                    seg[raw == rid] = ESD_INSTRUMENT_CLASS_ID
                ignore = (raw == RAW_INVALID_ID)
                knife = (raw == RAW_KNIFE_ID)
            else:
                seg = np.zeros((H0, W0), dtype=np.uint8)
                ignore = np.zeros((H0, W0), dtype=bool)
                knife = np.zeros((H0, W0), dtype=bool)

            cg = self._load_contact_gt(clip_dir, frame)
            if cg is not None and self._contact_excluded(clip_dir):
                cg = None
            if cg is not None:
                tip0 = np.array(cg['tip_uv_left']) if cg['tip_valid'] else None
                tissue0 = np.array(cg['tissue_uv_left'])
                tmask0 = np.array(cg['tissue_mask'], dtype=np.int64)
                contact_state = int(cg['contact_state'])
                d_side = np.array([-1.0 if v is None else float(v) for v in cg['d_side_mm']])
                d_side_valid = np.array(cg['d_side_valid'], dtype=np.int64)
                nearest_idx = int(cg['nearest_idx'])
                dp = self._load_dperp(clip_dir, frame)
                if dp is None:
                    d_side_valid = np.zeros(K_TISSUE, dtype=np.int64)
                else:
                    pv = np.array(dp['d_perp_valid'], dtype=np.int64)
                    d_side = np.array([-1.0 if v is None else float(v)
                                       for v in dp['d_perp_mm']])
                    d_side_valid = d_side_valid * pv
            else:
                tip0, tissue0 = None, np.full((K_TISSUE, 2), -1.0)
                tmask0 = np.zeros(K_TISSUE, dtype=np.int64)
                contact_state = 255
                d_side = np.full(K_TISSUE, -1.0); d_side_valid = np.zeros(K_TISSUE, dtype=np.int64)
                nearest_idx = -1

            kp_lab = self._draw_kp_label(H0, W0, tip0, tissue0, tmask0)

            mask_stack = np.stack([seg.astype(np.uint16),
                                   ignore.astype(np.uint16),
                                   kp_lab,
                                   knife.astype(np.uint16)], axis=-1)

            rgb_a, intr_a, depth_a, mask_a = self._crop_resize_if_necessary(
                rgb, self.intrinsic.copy(), resolution, rng=rng, info=impath,
                depthmap=depth, mask=mask_stack)
            mask_a = np.asarray(mask_a)
            seg_a = mask_a[..., 0].astype(np.uint8)
            ignore_a = mask_a[..., 1].astype(bool)
            kp_a = mask_a[..., 2].astype(np.uint16)
            knife_a = mask_a[..., 3].astype(bool)

            tip_uv, tip_valid, tissue_uv, tissue_mask = self._recover_kp(kp_a)

            label_unique = np.unique(seg_a)
            segmap_sep = np.stack([(seg_a == lbl) for lbl in label_unique], axis=0).astype(bool)
            seglabel_sep = label_unique.astype(np.int64)

            views.append(dict(
                img=rgb_a,
                depthmap=depth_a.astype(np.float32),
                camera_pose=np.eye(4, dtype=np.float32),           # left FS has no pose (like Hamlyn)
                camera_intrinsics=intr_a.astype(np.float32),
                segmask=segmap_sep,
                segclass=seglabel_sep,
                ignore_mask=ignore_a,
                dataset=self.dataset_label,
                label=osp.basename(clip_dir),
                instance=frame,
                tip_uv=tip_uv.astype(np.float32),
                tip_valid=np.array(tip_valid),
                instr_mask=(seg_a == ESD_INSTRUMENT_CLASS_ID),
                knife_mask=knife_a,
                tissue_uv=tissue_uv.astype(np.float32),
                tissue_kp_mask=tissue_mask,
                contact_state=np.array(contact_state, dtype=np.int64),
                d_side_mm=d_side.astype(np.float32),
                d_side_valid=d_side_valid,
                nearest_idx=np.array(nearest_idx, dtype=np.int64),
            ))
        return views
