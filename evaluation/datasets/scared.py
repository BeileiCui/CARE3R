"""
SCARED relpose dataset loader (mirrors datasets/c3vd.py).

Reuses the SCARED training tree directly (no data copy). Each test keyframe is
one sequence; RGB frames live in ``{seq}/data/rgb_left_ds2/{:06d}.png`` and the
per-frame world-to-camera pose in ``{seq}/data/frame_data/frame_data{:06d}.json``
under the ``camera-pose`` key. ``extrs`` are returned as w2c, matching c3vd.py.
"""

import os.path as osp
import os
import glob
import numpy as np
import torch
import json

from typing import Optional, Union, Iterable
from PIL import Image, ImageFile
from torch.utils.data import Dataset
from tqdm import tqdm


Image.MAX_IMAGE_PIXELS = None
ImageFile.LOAD_TRUNCATED_IMAGES = True


class SCAREDDataset(Dataset):
    def __init__(
        self,
        SCARED_DIR,
        split="test",
        seq_list=None,
        min_num_images=50,
        sort_by_filename=False,
        cache_file="data/dataset_cache/scared_relpose_cache.npy",
    ):
        self.SCARED_DIR = SCARED_DIR
        print(f"[SCARED-{split}] SCARED_DIR is {SCARED_DIR}")

        self.split = split
        # Same intrinsics as the SCARED training loader (normalized × frame size).
        self.intrinsic = np.array([[0.82, 0, 0.5],
                                   [0, 1.02, 0.5],
                                   [0, 0, 1]], dtype=np.float32)
        self.intrinsic[0, :] *= 640
        self.intrinsic[1, :] *= 512

        if osp.exists(cache_file):
            print(f"[SCARED-{split}] Loading from cache file: {cache_file}")
            self.metadata = np.load(cache_file, allow_pickle=True).item()
            self.sequence_list = sorted(list(self.metadata.keys()))
        else:
            # Default to the SCARED test split (dataset_8/9, 4 keyframes each).
            if seq_list is None:
                seq_list = [
                    "dataset_8/keyframe_1", "dataset_8/keyframe_2",
                    "dataset_8/keyframe_3", "dataset_8/keyframe_4",
                    "dataset_9/keyframe_1", "dataset_9/keyframe_2",
                    "dataset_9/keyframe_3", "dataset_9/keyframe_4",
                ]
            self.sequence_list = list(seq_list)

            self.metadata = {}
            for seq in tqdm(self.sequence_list, desc=f"[SCARED-{split}] Creating metadata..."):
                rgb_dir = osp.join(SCARED_DIR, seq, "data", "rgb_left_ds2")
                rgb_files = sorted(glob.glob(osp.join(rgb_dir, "*.png")))

                seq_info = []
                for impath in rgb_files:
                    stem = osp.splitext(osp.basename(impath))[0]  # e.g. "000000"
                    pose_path = osp.join(
                        SCARED_DIR, seq, "data", "frame_data",
                        f"frame_data{stem}.json"
                    )
                    if not osp.isfile(pose_path):
                        continue
                    with open(pose_path, "r") as f:
                        data = json.load(f)
                    # camera-pose is world-to-camera (training loader inverts it
                    # to get c2w); c3vd.py stores w2c in extrinsics, so keep w2c.
                    w2c = np.array(data["camera-pose"], dtype=np.float32).reshape([4, 4])
                    seq_info.append({
                        "idx": int(stem),
                        "filepath": osp.join(seq, "data", "rgb_left_ds2", f"{stem}.png"),
                        "intrinsics": torch.tensor(self.intrinsic),
                        "extrinsics": torch.tensor(w2c),
                    })

                self.metadata[seq] = seq_info

            os.makedirs(osp.dirname(cache_file), exist_ok=True)
            np.save(cache_file, self.metadata)

        self.min_num_images = min_num_images
        self.sort_by_filename = sort_by_filename

        print(f"[SCARED-{split}] Data size: {len(self)}")

    def __len__(self):
        return len(self.sequence_list)

    def get_seq_framenum(self, index: Optional[int] = None, sequence_name: Optional[str] = None):
        if sequence_name is None:
            if index is None:
                raise ValueError("Please specify either index or sequence_name")
            sequence_name = self.sequence_list[index]
        return len(self.metadata[sequence_name])

    def __getitem__(self, idx_N):
        index, n_per_seq = idx_N
        sequence_name = self.sequence_list[index]
        metadata = self.metadata[sequence_name]
        ids = np.random.choice(len(metadata), n_per_seq, replace=False)
        return self.get_data(index=index, ids=ids)

    def get_data(
            self,
            index: Optional[int] = None,
            sequence_name: Optional[str] = None,
            ids: Union[Iterable, None] = None,
        ):
        if sequence_name is None:
            if index is None:
                raise ValueError("Please specify either index or sequence_name")
            sequence_name = self.sequence_list[index]
        metadata = self.metadata[sequence_name]

        if ids is None:
            ids = np.arange(len(metadata))
        annos = [metadata[i] for i in ids]
        if self.sort_by_filename:
            annos = sorted(annos, key=lambda x: x["filepath"])

        image_paths: list = [""] * len(annos)
        extrinsics: torch.Tensor = torch.eye(4, 4)[None].repeat(len(annos), 1, 1)
        intrinsics: torch.Tensor = torch.eye(3, 3)[None].repeat(len(annos), 1, 1)

        for idx, anno in enumerate(annos):
            image_paths[idx] = osp.join(self.SCARED_DIR, anno["filepath"])
            extrinsics[idx]  = anno["extrinsics"]
            intrinsics[idx]  = anno["intrinsics"]

        batch = {"seq_id": sequence_name, "n": len(metadata), "ind": torch.tensor(ids)}
        batch["image_paths"] = image_paths
        batch["extrs"] = extrinsics
        batch["intrs"] = intrinsics

        return batch
