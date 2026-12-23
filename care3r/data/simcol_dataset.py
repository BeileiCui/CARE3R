from care3r.data.base.base_dataset import BaseDataset
from care3r.data.base.utils import readlines
import os
import numpy as np
import os.path as osp
from PIL import Image
from care3r.data.base.transforms import *
from tqdm import tqdm
import glob
from scipy.spatial.transform import Rotation as R

def transformation_from_parameters(axisangle, translation, invert=False):
    """Convert the network's (axisangle, translation) output into a 4x4 matrix
    """
    R = rot_from_axisangle(axisangle)
    t = translation.clone()

    if invert:
        R = R.transpose(1, 2)
        t *= -1

    T = get_translation_matrix(t)

    if invert:
        M = torch.matmul(R, T)
    else:
        M = torch.matmul(T, R)

    return M


def get_translation_matrix(translation_vector):
    """Convert a translation vector into a 4x4 transformation matrix
    """
    T = torch.zeros(translation_vector.shape[0], 4, 4).to(device=translation_vector.device)

    t = translation_vector.contiguous().view(-1, 3, 1)

    T[:, 0, 0] = 1
    T[:, 1, 1] = 1
    T[:, 2, 2] = 1
    T[:, 3, 3] = 1
    T[:, :3, 3, None] = t

    return T


def rot_from_axisangle(vec):
    """Convert an axisangle rotation into a 4x4 transformation matrix
    (adapted from https://github.com/Wallacoloo/printipi)
    Input 'vec' has to be Bx1x3
    """
    angle = torch.norm(vec, 2, 2, True)
    axis = vec / (angle + 1e-7)

    ca = torch.cos(angle)
    sa = torch.sin(angle)
    C = 1 - ca

    x = axis[..., 0].unsqueeze(1)
    y = axis[..., 1].unsqueeze(1)
    z = axis[..., 2].unsqueeze(1)

    xs = x * sa
    ys = y * sa
    zs = z * sa
    xC = x * C
    yC = y * C
    zC = z * C
    xyC = x * yC
    yzC = y * zC
    zxC = z * xC

    rot = torch.zeros((vec.shape[0], 4, 4)).to(device=vec.device)

    rot[:, 0, 0] = torch.squeeze(x * xC + ca)
    rot[:, 0, 1] = torch.squeeze(xyC - zs)
    rot[:, 0, 2] = torch.squeeze(zxC + ys)
    rot[:, 1, 0] = torch.squeeze(xyC + zs)
    rot[:, 1, 1] = torch.squeeze(y * yC + ca)
    rot[:, 1, 2] = torch.squeeze(yzC - xs)
    rot[:, 2, 0] = torch.squeeze(zxC - ys)
    rot[:, 2, 1] = torch.squeeze(yzC + xs)
    rot[:, 2, 2] = torch.squeeze(z * zC + ca)
    rot[:, 3, 3] = 1

    return rot

class SimColDataset(BaseDataset):
    CM_TO_MM = 10.0            # SavedPosition_*.txt is in cm (see get_pose)

    def __init__(
        self,
        data_root=None,
        verbose=False,
        max_distance=10,                     # 10
        **kwargs
    ):
        super().__init__(**kwargs)

        assert data_root is not None

        self.verbose = verbose
        self.dataset_label = 'SimCol'
        mode = self.mode
        self.data_root = data_root
        self.max_distance = max_distance

        if mode == 'train':
            self.files = readlines(os.path.join(self.data_root, 'misc', 'train_file.txt'))
        else:
            self.files = readlines(os.path.join(self.data_root, 'misc', 'test_file.txt'))

        self.rescale_factor = 200 / 65535

        self.intrinsic = np.array([[0.479, 0, 0.5],
                           [0, 0.479, 0.5],
                           [0, 0, 1]], dtype=np.float32)
        self.intrinsic[0, :] *= 475
        self.intrinsic[1, :] *= 475

        if not os.path.exists(f'data/dataset_cache/simcol_{self.mode}_cache.npy'):
            self.sequences = []
            self.num_imgs = {}
            for file in tqdm(self.files):
                seq, sub_seq = os.path.split(file[:-1])
                rgb_paths = osp.join(data_root, seq, sub_seq, 'FrameBuffer*.png')
                rgb_paths_all = glob.glob(rgb_paths)
                if self.mode == 'test':
                    rgb_paths_all = rgb_paths_all
                self.num_imgs[(seq, sub_seq)] = len(rgb_paths_all)
                self.sequences.append((seq, sub_seq))

            np.save(f'data/dataset_cache/simcol_{self.mode}_cache', dict(sequences=self.sequences, num_imgs=self.num_imgs))

        else:
            npy = np.load(f'data/dataset_cache/simcol_{self.mode}_cache.npy', allow_pickle=True).item()
            self.sequences = npy['sequences']
            self.num_imgs = npy['num_imgs']

        if self.verbose:
            print(f'[{self.dataset_label}] Sequences of {self.dataset_label} dataset:', self.sequences)

        print(f'[{self.dataset_label}] Found {len(self.sequences)} unique videos in {data_root}', flush=True)

    def __len__(self):
        return len(self.sequences)

    def get_pose(self, seq, sub_seq, idx):
        with open(osp.join(self.data_root, seq) + '/SavedPosition_' + sub_seq[7:] + '.txt', 'r') as f:
            loc_lines = f.readlines()
        with open(osp.join(self.data_root, seq) + '/SavedRotationQuaternion_' + sub_seq[7:] + '.txt', 'r') as f:
            rot_lines = f.readlines()

        # SavedPosition is in CENTIMETRES; the depth (rescale_factor) is millimetres.
        # Reprojecting frame i's depth into frame j through the relative pose gives a
        # median depth error of 0.6-1.6 % (the 0.78 mm quantisation floor) with x10 and
        # 4-31 % without, growing with the baseline (2026-09-24).  Before this fix every
        # SimCol camera translation was 10x too short relative to its own scene.
        locations = np.array([list(map(float, loc_lines[i].split())) for i in [0, idx]]) * self.CM_TO_MM
        rotations = np.array([list(map(float, rot_lines[i].split())) for i in [0, idx]])
        poses = np.concatenate([locations, rotations], 1)
        r = R.from_quat(rotations).as_matrix()

        TM = np.eye(4)
        TM[1, 1] = -1

        P0 = np.concatenate((r[0], locations[0].reshape((3, 1))), 1)
        P0 = np.concatenate((P0, np.array([0.0, 0.0, 0.0, 1.0]).reshape((1, 4))), 0)
        c2w0 = TM @ P0 @ TM   # Translate between left and right handed systems

        Pi = np.concatenate((r[1], locations[1].reshape((3, 1))), 1)
        Pi = np.concatenate((Pi, np.array([0.0, 0.0, 0.0, 1.0]).reshape((1, 4))), 0)
        Pi_left = TM @ Pi @ TM   # Translate between left and right handed systems
        c2w = Pi_left
        c2w = np.matmul(np.linalg.inv(c2w0), c2w)
        return poses, c2w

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

        # idxs = [0, 10]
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
            impath = osp.join(base_path, scene[1], 'FrameBuffer_{:04d}.png'.format(idx))
            depthpath = osp.join(base_path, scene[1], 'Depth_{:04d}.png'.format(idx))
            _, camera_pose = self.get_pose(scene[0], scene[1], idx)

            assert np.isfinite(camera_pose).all(), 'Infinite in camera pose for view'
            assert ~np.isnan(camera_pose).any(), 'NaN in camera pose for view'

            rgb_image = np.array(Image.open(impath).resize((475, 475), resample=Image.LANCZOS))[..., :3]

            depthmap = Image.open(depthpath).resize((475, 475), resample=Image.NEAREST)
            depthmap = np.array(depthmap)
            depthmap = depthmap.astype(np.float32) * self.rescale_factor

            tissue_mask = np.zeros_like(depthmap).astype(np.float32)
            tissue_mask[depthmap > 0] = 1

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
