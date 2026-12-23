"""
Reference:
[PoseDiffusion](https://github.com/facebookresearch/PoseDiffusion/blob/main/pose_diffusion/datasets/re10k.py)
"""

import os.path as osp
import os
import numpy as np
import torch
import json

from typing import Optional, Union, Iterable
from PIL import Image, ImageFile
from torch.utils.data import Dataset
from tqdm import tqdm


Image.MAX_IMAGE_PIXELS = None
ImageFile.LOAD_TRUNCATED_IMAGES = True

class C3VDDataset(Dataset):
    def __init__(
        self,
        C3VD_DIR,
        split="test",
        min_num_images=50,
        sort_by_filename=False,
        cache_file="data/dataset_cache/c3vd_test1756_cache.npy",
        seq_file=None, # "datasets/re10k_test_1756.txt"
    ):

        self.C3VD_DIR = C3VD_DIR
        print(f"[C3VD_DIR-{split}] C3VD_DIR is {C3VD_DIR}")

        self.split = split
        self.intrinsic = np.array([[0.594, 0, 0.495],
                                [0, 0.742, 0.506],
                                [0, 0, 1]], dtype=np.float32)
        self.intrinsic[0, :] *= 640
        self.intrinsic[1, :] *= 512

        if osp.exists(cache_file):
            print(f"[C3VD-{split}] Loading from cache file: {cache_file}")
            self.metadata = np.load(cache_file, allow_pickle=True).item()
            self.sequence_list = sorted(list(self.metadata.keys()))
        elif split == "test":
            if seq_file is not None:
                with open(seq_file, "r") as f:
                    seq_list = f.readlines()
                self.sequence_list = [x.strip() for x in seq_list]
            else:
                self.test_files = np.array([0, 2, 5, 9, 12, 16, 19, 21])
                self.sequence_list = os.listdir(C3VD_DIR)
                self.sequence_list = [name for name in os.listdir(C3VD_DIR) if os.path.isdir(os.path.join(C3VD_DIR, name))]
                self.sequence_list.sort()
                self.sequence_list = [self.sequence_list[i] for i in self.test_files]

            self.metadata = {}
            for seq in tqdm(self.sequence_list, desc=f"[C3VD-{split}] Creating metadata..."):
                anno_path = osp.join(C3VD_DIR, seq, "pose.txt")

                with open(anno_path, 'r') as f:
                    annos = f.read().splitlines()

                seq_info = []
                for idx, anno in enumerate(annos):
                    values = anno.split(',')
                    pose = np.array(values).astype(np.float32).reshape([4,4]).T
                    pose = np.linalg.inv(pose) # convert c2w to w2c
                    seq_info.append({
                        "idx": idx,
                        "filepath": osp.join(seq, '{:04d}_color.png'.format(idx)),
                        "intrinsics": torch.tensor(self.intrinsic),
                        "extrinsics": torch.tensor(pose),
                    })

                self.metadata[seq] = seq_info

            np.save(cache_file, self.metadata)
        elif split == "train":
            raise ValueError("We don't want to train on C3VD")
        else:
            raise ValueError("please specify correct set")

        self.min_num_images = min_num_images
        self.sort_by_filename = sort_by_filename

        print(f"[C3VD-{split}] Data size: {len(self)}")

    def __len__(self):
        return len(self.sequence_list)

    def get_seq_framenum(self, index: Optional[int] = None, sequence_name: Optional[str] = None):
        if sequence_name is None:
            if index is None:
                raise ValueError("Please specify either index or sequence_name")
            sequence_name = self.sequence_list[index]
        return len(self.metadata[sequence_name])

    def __getitem__(self, idx_N):
        """Fetch item by index and a dynamic variable n_per_seq."""

        # Different from most pytorch datasets,
        # here we not only get index, but also a dynamic variable n_per_seq
        # supported by DynamicBatchSampler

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

        image_paths: list      = [""] * len(annos)

        extrinsics: torch.Tensor = torch.eye(4, 4)[None].repeat(len(annos), 1, 1)
        intrinsics: torch.Tensor = torch.eye(3, 3)[None].repeat(len(annos), 1, 1)

        for idx, anno in enumerate(annos):
            filepath = anno['filepath']
            impath = osp.join(self.C3VD_DIR, filepath)

            image_paths[idx]      = impath
            extrinsics[idx]       = anno["extrinsics"]
            intrinsics[idx]       = anno["intrinsics"]

        batch = {"seq_id": sequence_name, "n": len(metadata), "ind": torch.tensor(ids)}
        batch['image_paths'] = image_paths
        batch["extrs"] = extrinsics
        batch["intrs"] = intrinsics

        return batch
