from care3r.data.base.base_dataset import BaseDataset
import os
import numpy as np
import os.path as osp
from PIL import Image
from care3r.data.base.transforms import *
from tqdm import tqdm


class HamlynDataset(BaseDataset):
    """
    Hamlyn Centre Laparoscopic / Endoscopic Video Dataset.

    Stereo surgical dataset with FoundationStereo-generated dense depth maps.

    Data structure:
    - Each sequence has image01/ (left), image02/ (right), depth01_fs/ (FS depth)
    - Calibration files: intrinsics.txt (3×3 K matrix), extrinsics.txt (3×4 [R|t])
    - Depth encoding: uint16 PNG, depth(mm) = pixel_value / 65535.0 * 250.0
    - Sequences 14-27 have black borders (valid cols: 180-589)

    Quality filtering:
    - Good quality: 01, 04, 05, 06, 08, 09, 11, 12, 14, 15, 16, 18, 20, 21, 22, 24, 27
    - Low quality (excluded): 17, 19, 23, 25, 26
    """

    def __init__(
        self,
        data_root=None,
        verbose=False,
        max_distance=60,
        **kwargs
    ):
        super().__init__(**kwargs)

        assert data_root is not None

        self.verbose = verbose
        self.dataset_label = 'Hamlyn'
        mode = self.mode
        self.data_root = data_root
        self.max_distance = max_distance

        # Good quality sequences (exclude 17, 19, 23, 25, 26)
        all_sequences = ['01', '04', '05', '06', '08', '09', '11', '12',
                        '14', '15', '16', '18', '20', '21', '22', '24', '27']

        self.sequences = []
        self.num_imgs = {}

        for seq in all_sequences:
            seq_dir = osp.join(data_root, f'rectified{seq}')
            if not osp.exists(seq_dir):
                continue

            # Count frames
            image_dir = osp.join(seq_dir, 'image01')
            if not osp.exists(image_dir):
                continue

            num_frames = len([f for f in os.listdir(image_dir) if f.endswith('.jpg')])
            if num_frames == 0:
                continue

            self.sequences.append(seq)
            self.num_imgs[seq] = num_frames

        self.sequences.sort()

        # Train/test split by sequence (not within sequence)
        # Split chosen to achieve ~80:20 frame ratio
        TRAIN_SEQUENCES = ['08', '12', '14', '15', '16', '18', '21', '24', '27']
        TEST_SEQUENCES = ['01', '04', '05', '06', '09', '11', '20', '22']

        if mode == 'train':
            self.sequences = [seq for seq in self.sequences if seq in TRAIN_SEQUENCES]
        else:  # test
            self.sequences = [seq for seq in self.sequences if seq in TEST_SEQUENCES]

        if self.verbose:
            total_frames = sum(self.num_imgs[seq] for seq in self.sequences)
            print(f'[{self.dataset_label}] {mode.upper()}: {len(self.sequences)} sequences, {total_frames} frames')
            print(f'[{self.dataset_label}] Sequences: {self.sequences}')

        print(f'[{self.dataset_label}] Found {len(self.sequences)} {mode} sequences in {data_root}', flush=True)

        # Depth rescaling: uint16 -> mm (max 250mm)
        self.max_depth = 250.0

        # Wide sequences (14-27) have black borders
        self.wide_sequences = [str(i).zfill(2) for i in range(14, 28)]

    def __len__(self):
        return len(self.sequences)

    def load_intrinsics(self, seq):
        """Load camera intrinsics from calibration file."""
        calib_path = osp.join(self.data_root, 'calibration', seq, 'intrinsics.txt')

        # Format: 3×4 projection matrix [K|0]
        # fx  0  cx 0
        # 0  fy  cy 0
        # 0   0   1 0
        with open(calib_path, 'r') as f:
            lines = f.readlines()

        K = np.zeros((3, 3), dtype=np.float32)
        for i, line in enumerate(lines):
            values = list(map(float, line.strip().split()))
            K[i, 0] = values[0]  # fx or 0
            K[i, 1] = values[1]  # 0 or fy or 0
            K[i, 2] = values[2]  # cx or cy or 1

        return K

    def _get_views(self, index, resolution, rng):
        seq = self.sequences[index]
        num_imgs = self.num_imgs[seq]
        valid_idxs = list(range(num_imgs))

        # Sample frames
        if self.frame_num > 16 and rng.random() < self.random_sample_thres:
            should_replace = len(valid_idxs) < self.frame_num
            idxs = list(rng.choice(valid_idxs, size=self.frame_num, replace=should_replace))
        else:
            # Sequential sampling with stride
            anchor_idx = rng.integers(0, num_imgs)
            max_distance = int(self.max_distance / 8 * self.frame_num)
            start = max(0, anchor_idx - max_distance)
            end = min(num_imgs - 1, start + 2 * max_distance)
            start = max(0, end - 2 * max_distance)
            valid_range = np.arange(start, end + 1)

            if rng.random() < 0.5:
                should_replace = len(valid_range) < self.frame_num
                idxs = list(rng.choice(valid_range, self.frame_num, replace=should_replace))
                idxs = [valid_idxs[i] for i in idxs]
            else:
                # Stratified sampling
                ref_frame = valid_idxs[anchor_idx]
                pool = [val for val in valid_range if val != anchor_idx]
                num_additional = self.frame_num - 1   # total views must equal frame_num

                if num_additional <= 0:
                    additional = []
                elif len(pool) >= num_additional:
                    # split into exactly num_additional strata -> one pick each
                    strata = np.array_split(pool, num_additional)
                    additional = [rng.choice(s) for s in strata]
                else:
                    should_replace = len(pool) < num_additional
                    additional = list(rng.choice(pool, num_additional, replace=should_replace)) if pool else [ref_frame] * num_additional

                idxs = [ref_frame] + [valid_idxs[i] for i in additional]

        avg_idxs_diff = (max(idxs) - min(idxs)) / self.frame_num if self.frame_num > 1 else 0

        self.this_views_info = dict(
            scene=seq,
            idxs=idxs,
        )

        base_path = osp.join(self.data_root, f'rectified{seq}')
        intrinsic = self.load_intrinsics(seq)

        # Check if wide sequence (has black borders)
        is_wide = seq in self.wide_sequences

        views = []
        for idx in idxs:
            impath = osp.join(base_path, 'image01', f'{idx:010d}.jpg')
            depthpath = osp.join(base_path, 'depth01_fs', f'{idx:010d}.png')

            # Camera pose: Hamlyn doesn't provide pose GT, use identity
            camera_pose = np.eye(4, dtype=np.float32)

            rgb_image = np.array(Image.open(impath))

            # Load depth (uint16, encoded as: depth_mm = pixel / 65535 * 250)
            depthmap = np.array(Image.open(depthpath)).astype(np.float32)
            depthmap = depthmap / 65535.0 * self.max_depth

            # Create valid mask (depth > 0, and exclude black borders for wide sequences)
            h, w = rgb_image.shape[:2]
            valid_mask = depthmap > 0

            if is_wide and w == 720:
                # Mask out black borders (cols 0-179 and 590-719)
                valid_mask[:, :180] = False
                valid_mask[:, 590:] = False

            # Create tissue mask from valid_mask
            tissue_mask = valid_mask.astype(np.float32)

            # Resize intrinsics if needed
            intrinsic_ = intrinsic.copy()

            rgb_image, intrinsic_, depthmap, tissue_mask = self._crop_resize_if_necessary(
                rgb_image, intrinsic_, resolution, rng=rng, info=impath,
                depthmap=depthmap, mask=tissue_mask)

            views.append(dict(
                img=rgb_image,
                depthmap=depthmap,
                tissue_mask=tissue_mask,
                camera_pose=camera_pose,
                camera_intrinsics=intrinsic_.astype(np.float32),
                dataset=self.dataset_label,
                label=seq,
                instance=str(idx),
                avg_idxs_diff=avg_idxs_diff
            ))

        return views
