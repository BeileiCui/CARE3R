from care3r.data.base.base_dataset import BaseDataset
from care3r.data.base.utils import readlines
import os, json
import numpy as np
import os.path as osp
from PIL import Image
from care3r.data.base.transforms import *
from tqdm import tqdm
import glob
import tifffile

class SCAREDDataset(BaseDataset):
    def __init__(
        self,
        data_root=None,
        verbose=False,
        max_distance=30,                    # 80
        **kwargs
    ):
        super().__init__(**kwargs)

        assert data_root is not None

        self.verbose = verbose
        self.dataset_label = 'SCARED'
        mode = self.mode
        self.data_root = data_root
        self.max_distance = max_distance

        if mode == 'train':
            self.files = readlines(os.path.join(self.data_root, 'train_file.txt'))
        else:
            self.files = readlines(os.path.join(self.data_root, 'test_file.txt'))
        self.rescale_factor = 150 / 65535

        self.intrinsic = np.array([[0.82, 0, 0.5],
                           [0, 1.02, 0.5],
                           [0, 0, 1]], dtype=np.float32)
        self.intrinsic[0, :] *= 640
        self.intrinsic[1, :] *= 512

        if not os.path.exists(f'data/dataset_cache/scared_{self.mode}_cache.npy'):
            self.sequences = []
            self.num_imgs = {}
            for file in tqdm(self.files):
                seq, sub_seq = os.path.split(file)
                depth_paths = osp.join(data_root, seq, sub_seq, 'data', 'depth_left_ds2_png' '/*.png')
                depth_paths_all = glob.glob(depth_paths)
                depth_paths_all.sort()
                nums = 0
                for depth_path in depth_paths_all:
                    depth_map = Image.open(depth_path)
                    depth_array = np.array(depth_map) * self.rescale_factor
                    if np.sum(depth_array) < 5000:
                        break
                    else:
                        nums += 1
                self.num_imgs[(seq, sub_seq)] = nums
                self.sequences.append((seq, sub_seq))
            np.save(f'data/dataset_cache/scared_{self.mode}_cache', dict(sequences=self.sequences, num_imgs=self.num_imgs))

        else:
            npy = np.load(f'data/dataset_cache/scared_{self.mode}_cache.npy', allow_pickle=True).item()
            self.sequences = npy['sequences']
            self.num_imgs = npy['num_imgs']

        if self.verbose:
            print(f'[{self.dataset_label}] Sequences of {self.dataset_label} dataset:', self.sequences)

        print(f'[{self.dataset_label}] Found {len(self.sequences)} unique videos in {data_root}', flush=True)

    def __len__(self):
        return len(self.sequences)

    def _get_views(self, index, resolution, rng):
        scene = tuple(self.sequences[index])
        num_imgs = self.num_imgs[(scene[0], scene[1])]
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

        avg_idxs_diff = (max(idxs) - min(idxs)) / self.frame_num
        idxs = sorted(idxs) if avg_idxs_diff < 4 else idxs
        self.this_views_info = dict(
            scene=scene,
            idxs=idxs,
        )

        base_path = osp.join(self.data_root, scene[0])
        intrinsic = self.intrinsic

        views = []
        for idx in idxs:
            impath = osp.join(base_path, scene[1], 'data', 'rgb_left_ds2', '{:06d}.png'.format(idx))
            depthpath = osp.join(base_path, scene[1], 'data', 'depth_left_ds2', 'scene_points{:06d}.tiff'.format(idx))
            posepath = osp.join(base_path, scene[1], 'data', 'frame_data', 'frame_data{:06d}.json'.format(idx))
            with open(posepath, 'r') as path:
                data = json.load(path)
                camera_pose = np.linalg.pinv(np.array(data['camera-pose']))

            assert np.isfinite(camera_pose).all(), 'Infinite in camera pose for view'
            assert ~np.isnan(camera_pose).any(), 'NaN in camera pose for view'

            rgb_image = np.array(Image.open(impath))[..., :3]
            depthmap = tifffile.imread(depthpath)
            depthmap = np.array(depthmap).astype(np.float32)

            tissue_mask = np.zeros_like(depthmap).astype(np.float32)
            # tissue_mask[depthmap > 0] = 1

            rgb_image, intrinsic_, depthmap, tissue_mask = self._crop_resize_if_necessary(
                rgb_image, intrinsic.copy(), resolution, rng=rng, info=impath, depthmap=depthmap, mask=tissue_mask)

            views.append(dict(
                img=rgb_image,
                depthmap=depthmap,
                tissue_mask=tissue_mask,
                camera_pose=camera_pose.astype(np.float32),
                camera_intrinsics=intrinsic_.astype(np.float32),
                dataset=self.dataset_label,
                label=scene,
                instance=str(idx),
                avg_idxs_diff=avg_idxs_diff
            ))
        return views
