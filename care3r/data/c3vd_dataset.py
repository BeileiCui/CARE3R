from care3r.data.base.base_dataset import BaseDataset
import os
import numpy as np
import os.path as osp
from PIL import Image
from care3r.data.base.transforms import *
from tqdm import tqdm
import glob


class C3VDDataset(BaseDataset):
    def __init__(
        self,
        data_root=None,
        verbose=False,
        max_distance=30,
        **kwargs
    ):
        super().__init__(**kwargs)

        assert data_root is not None

        self.verbose = verbose
        self.dataset_label = 'C3VD'
        mode = self.mode
        self.data_root = data_root
        self.max_distance = max_distance

        self.sequences = os.listdir(data_root)
        self.sequences = [name for name in os.listdir(data_root) if os.path.isdir(os.path.join(data_root, name))]
        self.sequences.sort()

        self.train_files = np.array([1, 3, 4, 6, 7, 8, 10, 11, 13, 14, 15, 17, 18, 20, 22])
        self.test_files = np.array([0, 2, 5, 9, 12, 16, 19, 21])
        self.rescale_factor = 100 / 65535

        self.intrinsic = np.array([[0.594, 0, 0.495],
                                [0, 0.742, 0.506],
                                [0, 0, 1]], dtype=np.float32)
        self.intrinsic[0, :] *= 640
        self.intrinsic[1, :] *= 512

        if mode == 'train':
            self.sequences = [self.sequences[i] for i in self.train_files]
        else:
            self.sequences = [self.sequences[i] for i in self.test_files]

        if self.verbose:
            print(f'[{self.dataset_label}] Sequences of {self.dataset_label} dataset:', self.sequences)

        print(f'[{self.dataset_label}] Found %d unique videos in %s' % (len(self.sequences), data_root), flush=True)

        if not osp.exists(f'data/dataset_cache/c3vd_{self.mode}_cache.npy'):
            self.num_imgs = {}
            for seq in tqdm(self.sequences):
                rgb_paths = osp.join(data_root, seq, '*_color.png')
                rgb_paths_all = glob.glob(rgb_paths)
                if self.mode == 'test':
                    rgb_paths_all = rgb_paths_all
                self.num_imgs[seq] = len(rgb_paths_all)

            np.save(f'data/dataset_cache/c3vd_{self.mode}_cache', self.num_imgs)
        else:
            self.num_imgs = np.load(f'data/dataset_cache/c3vd_{self.mode}_cache.npy', allow_pickle=True).item()

    def __len__(self):
        return len(self.sequences)

    def get_pose(self, base_path, idx):
        file_path = osp.join(base_path, "pose.txt")
        with open(file_path, 'r') as f:
            lines = f.read().splitlines()
        values = lines[idx].split(',')
        pose = np.array(values).astype(np.float32).reshape([4,4]).T

        return pose

    def _get_views(self, index, resolution, rng):
        scene = self.sequences[index]
        num_imgs = self.num_imgs[scene]
        valid_idxs = [i for i in range(num_imgs)]
        num_imgs = len(valid_idxs)

        if self.frame_num > 16 and rng.random() < self.random_sample_thres:
            all_keys = valid_idxs
            should_replace = len(all_keys) < self.frame_num
            idxs = list(rng.choice(all_keys, size=self.frame_num, replace=should_replace))
        else:
            idxs = [rng.integers(0, num_imgs)]
            max_distance = int(self.max_distance / 8 * self.frame_num)
            start_idx = max(0, idxs[-1] - max_distance)
            end_idx = min(num_imgs-1, start_idx + 2*max_distance)
            start_idx = max(0, end_idx - 2*max_distance)
            valid_indices = np.arange(start_idx, end_idx + 1)

            if rng.random() < 0.5:
                should_replace = len(valid_indices) < self.frame_num - 1
                idxs.extend(list(rng.choice(valid_indices, self.frame_num-1, replace=should_replace)))
                idxs = [valid_idxs[i] for i in idxs]
            else:
                ref_frame_val = idxs[0]
                num_additional_to_select = self.frame_num - 1
                additional_selected_values = []
                pool_for_others_values = [val for val in valid_indices]
                pool_for_others_values.sort()

                should_replace_for_others = len(pool_for_others_values) < num_additional_to_select

                if not pool_for_others_values:
                    if should_replace_for_others:
                        additional_selected_values = [ref_frame_val] * num_additional_to_select
                else:
                    if not should_replace_for_others and len(pool_for_others_values) >= num_additional_to_select:
                        strata = np.array_split(pool_for_others_values, num_additional_to_select+1)
                        for stratum in strata:
                            if len(stratum) > 0 and ref_frame_val not in stratum:
                                additional_selected_values.append(rng.choice(stratum))
                    else:
                        additional_selected_values = list(rng.choice(
                            pool_for_others_values,
                            num_additional_to_select,
                            replace=(should_replace_for_others or (len(pool_for_others_values) < num_additional_to_select))
                        ))

                idxs = [ref_frame_val, *additional_selected_values]
                idxs = [valid_idxs[idx] for idx in idxs]

        self.this_views_info = dict(
            scene=scene,
            idxs=idxs,
        )

        base_path = osp.join(self.data_root, scene)
        intrinsic = self.intrinsic

        views = []
        for idx in idxs:
            impath = osp.join(base_path, '{:04d}_color.png'.format(idx))
            depthpath = osp.join(base_path, '{:04d}_depth.tiff'.format(idx))
            camera_pose = self.get_pose(base_path, idx)

            assert np.isfinite(camera_pose).all(), 'Infinite in camera pose for view'
            assert ~np.isnan(camera_pose).any(), 'NaN in camera pose for view'

            rgb_image = np.array(Image.open(impath).resize((640, 512), resample=Image.LANCZOS))

            depthmap = Image.open(depthpath).resize((640, 512), resample=Image.NEAREST)
            depthmap = np.array(depthmap)
            depthmap = depthmap.astype(np.float32) * self.rescale_factor

            tissue_mask = np.zeros_like(depthmap).astype(np.float32)

            rgb_image, intrinsic_, depthmap = self._crop_resize_if_necessary(
                rgb_image, intrinsic.copy(), resolution, rng=rng, info=impath, depthmap=depthmap)

            views.append(dict(
                img=rgb_image,
                depthmap=depthmap,
                camera_pose=camera_pose.astype(np.float32),
                camera_intrinsics=intrinsic_.astype(np.float32),
                dataset=self.dataset_label,
                label=scene,
                instance=str(idx),
            ))
        return views
