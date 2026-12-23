from care3r.data.base.base_dataset import BaseDataset
import os
import os.path as osp
import glob
import numpy as np
from PIL import Image
from care3r.data.base.transforms import *
from tqdm import tqdm

# Rendering intrinsics, shared by KidneyDepthMetric and KidneyDepthSLAM (README + paper).
# Native resolution 1080x1042. The principal point really is off-centre (cx=501 vs W/2=540);
# a centred K was tried in the convention search below and fitted slightly WORSE, so the
# published K is the right one.
KD_INTRINSICS = np.array([[877.070373, 0.0, 501.079535],
                          [0.0, 854.575734, 549.858103],
                          [0.0, 0.0, 1.0]], dtype=np.float32)

# depth PNG is 8-bit; the stored code is floor(z) with z in MILLIMETRES (see class docstring).
# +0.5 recovers the bin centre.
KD_DEQUANT_OFFSET = 0.5

# Blender -> OpenCV camera axes (BlenderProc renders with -Z forward, +Y up).
_GL2CV = np.diag([1.0, -1.0, -1.0]).astype(np.float64)

# Appearance axes. Depth is INDEPENDENT of both (verified: max 1 code of rounding noise
# between the 8 variants of one trajectory), so these multiply the image count 8x while
# adding zero new geometry.  Kept as constructor filters, not hardcoded, because the
# dataset paper's own ablation (Table 1, DAv2 AbsRel) says they are not equally useful:
#   Light: dynamic 0.156 | Light: static 0.270 | Complete 0.139
#   Shape: ct & stones 0.140 | Shape: cylinder & torus 0.406 | Complete 0.139
# i.e. cylinder+torus move Complete by 0.001, and static light "does not contribute
# significantly" (their words).  Defaults keep everything; ablate via config.
KD_MATERIALS = ('skin', 'flesh', 'marble', 'painted')
KD_LIGHTS = ('dynamic', 'static')
KD_SHAPES = ('ct', 'cylinder', 'torus', 'stones')

# Held-out geometry groups.  A GROUP is a (shape, trajectory) pair, NOT a leaf directory:
# all 8 appearance variants of one trajectory share the same depth and the same camera
# path, so splitting at leaf level would put the identical geometry on both sides.
# `stones/traj_random_2` is the exception -- its 8 renders are INDEPENDENT (different
# frame counts 188..195, different depth), so each render is its own group and is named
# '<shape>/<traj>#<material>_<light>'.
KD_TEST_GROUPS = (
    'torus/traj_1',                             # 200 frames x 8 variants = 1600 images
    'stones/traj_random_2#painted_dynamic',     # 193
    'stones/traj_random_2#painted_static',      # 195
)

# KidneyDepthSLAM/Seq_03 is ONE continuous 2300-frame exploration, so it is split
# temporally instead: the tail visits calyces the head never enters.  The gap keeps the
# boundary frames (which overlap almost completely) out of both splits.
KD_SLAM_TRAIN_END = 1800
KD_SLAM_TEST_START = 1840


class KidneyDepthDataset(BaseDataset):
    """
    KidneyDepth (Oliva-Maza et al., DLR / Univ. Freiburg / KIT) -- synthetic flexible
    ureteroscopy (fURS).  https://zenodo.org/records/14893421

    The only KIDNEY / upper-urinary-tract data in the mixture; every other dataset is
    colon or abdominal.  Its depth range is also the nearest in the corpus by ~4x
    (p50 7 mm, p99 26 mm, max 46 mm, vs C3VD's z_far of 100 mm).

    Layout under data_root/:
      KidneyDepthMetric/<shape>/<material>/<light>/<traj>/{images,depth}/NNNN.png
          shape    : ct (CT-derived kidney mesh) | stones | cylinder | torus
          material : skin | flesh | marble | painted
          light    : dynamic (flashlight moving with the camera) | static
          traj     : traj_1 | traj_2 | traj_random_2
          8740 images, but only 2440 distinct viewpoints -- see KD_MATERIALS above.
          NO pose files -> camera_pose is identity, as for Hamlyn.
      KidneyDepthSLAM/Seq_03/{images,depth}/NNNN.png + gt_traj.txt
          2300 frames WITH pose GT.  The subset on disk has only Seq_03; the full
          release has Seq_01..Seq_05.
      KidneyDepthfURS/*.png
          51 REAL ureteroscopic frames, but no depth / pose / seg of any kind.
          NOT loaded -- there is nothing to supervise against.

    DEPTH ENCODING (not documented by the dataset; recovered here and verified).
    The depth PNGs are 8-bit GREYSCALE, which normally means the metric scale is lost.
    It is not, because the code is simply `floor(z)` with z in millimetres:

      * Scale is GLOBAL, not per-frame: min/max drift between frames and never touch
        0/255 (a per-frame min-max normalisation would pin them there every frame).
      * Multi-view reprojection using Seq_03's gt_traj identifies the whole convention.
        Sweeping euler order x camera axes x intrinsics x pose offset x scale, the
        unique minimum is:
            euler   'xyz' EXTRINSIC, i.e. R = Rz @ Ry @ Rx   (Blender's default XYZ)
            axes    R_cv = R @ diag(1,-1,-1)                 (GL -> CV)
            K       the published K above
            scale   1 depth code == 1 trajectory unit  (fine sweep min at a~0.95-1.0)
            offset  b = +0.5 fits better than b = 0     -> the code is floor(), not round()
        Residual median AbsRel 0.037.
      * The trajectory unit is MILLIMETRES: the paper reports SLAM ATE in [mm] for these
        very sequences (Table 2, 0.15-2.81 mm).  Independently consistent with the
        geometry -- the trajectory bbox is 55.9 units and total path length 329 units,
        i.e. a ~5.6 cm collecting system explored with 33 cm of scope travel.

    THE COST: the corpus occupies only codes 0..46 of 256, median code 7.  So the GT
    carries a 1 mm quantisation step on a scene whose median depth is 7.5 mm:

        code  0  z<1 mm, no usable value  ->  DROPPED (0.4 % of pixels)
        code  1  1.5 mm +- 33 %           |
        code  2  2.5 mm +- 20 %           |  5.7 % of pixels
        code  4  4.5 mm +- 11 %           |  25 % of pixels are <= this
        code  7  7.5 mm +-  6.7 %         |  the median pixel
        code 20 20.5 mm +-  2.4 %

    The reprojection residual above (3.7 %) IS this quantisation floor, not a residual
    convention error: two independently rounded depths differ by a predicted 5.4 %
    median, and bilinear resampling smooths that down to what is measured.  Consequence:
    the dataset is a training set, NOT an evaluation set -- one cannot claim an AbsRel
    below ~4 % on it, and it is synthetic, so it would test sim-to-sim anyway.  SERV-CT
    stays the zero-shot set.  (For reference the dataset paper's own best fine-tuned
    DAv2 sits at AbsRel 0.139, far above the floor.)

    `min_code` masks the low tail.  DEFAULT 1 = drop only code 0.  Raising it to 3 buys
    a cleaner label at the price of the NEAR field, which is precisely the regime this
    dataset uniquely contributes, so the trade is deliberately left to the config.

    `min_frame_max_code` drops whole DEGENERATE frames -- ones where the scope is jammed
    against the wall and the entire map collapses into 2-3 codes (max code <= 3 in 1.9 %
    of Metric frames, 0.4 % of SLAM).  Those frames carry no depth structure at all, so
    dropping the frame is more surgical than masking its pixels.  Requires one pass over
    the depth PNGs, cached in data/dataset_cache/ like C3VD.
    """

    def __init__(
        self,
        data_root=None,
        verbose=False,
        max_distance=30,
        shapes=None,
        materials=None,
        lights=None,
        include_metric=True,
        include_slam=True,
        min_code=1,
        min_frame_max_code=4,
        **kwargs
    ):
        super().__init__(**kwargs)

        assert data_root is not None

        self.verbose = verbose
        self.dataset_label = 'KidneyDepth'
        self.data_root = data_root
        self.max_distance = max_distance
        self.min_code = int(min_code)
        self.min_frame_max_code = int(min_frame_max_code)

        self.shapes = tuple(shapes) if shapes is not None else KD_SHAPES
        self.materials = tuple(materials) if materials is not None else KD_MATERIALS
        self.lights = tuple(lights) if lights is not None else KD_LIGHTS

        mode = self.mode
        self.intrinsic = KD_INTRINSICS.copy()

        # ---- enumerate sequences (cached: the degenerate-frame filter reads every depth PNG)
        cache_path = osp.join('data', 'dataset_cache', f'kidneydepth_{mode}_cache.npy')
        # data_root is IN the key on purpose: the cached sequences store ABSOLUTE
        # img_dir/depth_dir paths, so a cache built on one machine is meaningless on
        # another.  Without this the cache would survive a migration and hand the
        # loader stale paths.  Including it makes a path change self-invalidating.
        cache_key = (osp.abspath(data_root), self.shapes, self.materials, self.lights,
                     bool(include_metric), bool(include_slam), self.min_frame_max_code)
        cached = None
        if osp.exists(cache_path):
            blob = np.load(cache_path, allow_pickle=True).item()
            if blob.get('key') == cache_key:
                cached = blob['sequences']
            elif self.verbose:
                print(f'[{self.dataset_label}] cache key changed, re-enumerating')

        if cached is not None:
            self.sequences = cached
        else:
            self.sequences = self._enumerate(mode, include_metric, include_slam)
            os.makedirs(osp.dirname(cache_path), exist_ok=True)
            np.save(cache_path, {'key': cache_key, 'sequences': self.sequences})

        total = sum(len(s['idxs']) for s in self.sequences)
        n_pose = sum(1 for s in self.sequences if s['poses'] is not None)
        print(f'[{self.dataset_label}] {len(self.sequences)} {mode} sequences '
              f'({total} frames, {n_pose} with pose GT) in {data_root}', flush=True)
        if self.verbose:
            for s in self.sequences:
                print(f"    {s['group']:46s} {len(s['idxs']):5d} frames "
                      f"{'pose' if s['poses'] is not None else '----'}")

    # ------------------------------------------------------------------ enumeration

    def _frame_ok(self, depth_dir, stems):
        """Keep frames whose depth map has some structure (max code >= min_frame_max_code)."""
        if self.min_frame_max_code <= 0:
            return list(range(len(stems)))
        keep = []
        it = tqdm(list(enumerate(stems)), desc=f'scan {osp.basename(osp.dirname(depth_dir))}',
                  leave=False) if self.verbose else enumerate(stems)
        for i, stem in it:
            d = np.array(Image.open(osp.join(depth_dir, stem)))
            if int(d.max()) >= self.min_frame_max_code:
                keep.append(i)
        return keep

    def _add_seq(self, out, group, img_dir, depth_dir, poses=None, frame_slice=None):
        stems = sorted(os.listdir(img_dir))
        if frame_slice is not None:
            stems = stems[frame_slice]
        if not stems:
            return
        base = 0 if frame_slice is None else (frame_slice.start or 0)
        keep = self._frame_ok(depth_dir, stems)
        if len(keep) < 2:
            return
        out.append(dict(
            group=group,
            img_dir=img_dir,
            depth_dir=depth_dir,
            stems=[stems[i] for i in keep],
            # absolute frame index, needed to look the pose up in gt_traj
            idxs=[base + i for i in keep],
            poses=None if poses is None else poses[[base + i for i in keep]],
        ))

    def _enumerate(self, mode, include_metric, include_slam):
        seqs = []

        if include_metric:
            root = osp.join(self.data_root, 'KidneyDepthMetric')
            for shape in self.shapes:
                for material in self.materials:
                    for light in self.lights:
                        pat = osp.join(root, shape, material, light, '*')
                        for traj_dir in sorted(glob.glob(pat)):
                            traj = osp.basename(traj_dir)
                            img_dir = osp.join(traj_dir, 'images')
                            depth_dir = osp.join(traj_dir, 'depth')
                            if not (osp.isdir(img_dir) and osp.isdir(depth_dir)):
                                continue
                            # `traj_random_*` renders are independent per material/light
                            group = (f'{shape}/{traj}#{material}_{light}'
                                     if 'random' in traj else f'{shape}/{traj}')
                            is_test = group in KD_TEST_GROUPS
                            if is_test != (mode != 'train'):
                                continue
                            self._add_seq(seqs, f'{group}[{material}/{light}]',
                                          img_dir, depth_dir)

        if include_slam:
            root = osp.join(self.data_root, 'KidneyDepthSLAM')
            for seq_dir in sorted(glob.glob(osp.join(root, 'Seq_*'))):
                img_dir = osp.join(seq_dir, 'images')
                depth_dir = osp.join(seq_dir, 'depth')
                traj_path = osp.join(seq_dir, 'gt_traj.txt')
                if not (osp.isdir(img_dir) and osp.isdir(depth_dir)):
                    continue
                poses = self._load_traj(traj_path) if osp.exists(traj_path) else None
                n_img = len(os.listdir(img_dir))
                # gt_traj.txt is ONE LINE SHORT of the image count (2299 vs 2300).
                # A fractional pose-index sweep (slerp-interpolated poses, 20-frame
                # baselines) puts the reprojection minimum at offset +0.00, not +1.00
                # (AbsRel 0.0352 vs 0.0392), so pose[i] belongs to image[i] and it is
                # the LAST image that has no pose.  The residual ambiguity is one frame
                # ~= 0.15 mm of camera travel, and a uniform index shift would largely
                # cancel in the relative poses CameraLoss actually consumes.
                if poses is not None and len(poses) < n_img:
                    n_img = len(poses)
                sl = (slice(0, min(KD_SLAM_TRAIN_END, n_img)) if mode == 'train'
                      else slice(KD_SLAM_TEST_START, n_img))
                self._add_seq(seqs, f'SLAM/{osp.basename(seq_dir)}',
                              img_dir, depth_dir, poses=poses, frame_slice=sl)

        return seqs

    @staticmethod
    def _load_traj(path):
        """gt_traj.txt rows are `x y z euler_x euler_y euler_z`, position in mm.

        Blender's default XYZ euler is EXTRINSIC, i.e. R = Rz @ Ry @ Rx (scipy's
        lowercase 'xyz'); the camera looks down -Z with +Y up, so the OpenCV c2w
        rotation is R @ diag(1,-1,-1).  Both were established by the reprojection
        search described in the class docstring -- do not "simplify" either one.
        """
        t = np.loadtxt(path, ndmin=2)
        n = len(t)
        poses = np.zeros((n, 4, 4), dtype=np.float32)
        cx, cy, cz = np.cos(t[:, 3]), np.cos(t[:, 4]), np.cos(t[:, 5])
        sx, sy, sz = np.sin(t[:, 3]), np.sin(t[:, 4]), np.sin(t[:, 5])
        for i in range(n):
            Rx = np.array([[1, 0, 0], [0, cx[i], -sx[i]], [0, sx[i], cx[i]]])
            Ry = np.array([[cy[i], 0, sy[i]], [0, 1, 0], [-sy[i], 0, cy[i]]])
            Rz = np.array([[cz[i], -sz[i], 0], [sz[i], cz[i], 0], [0, 0, 1]])
            poses[i, :3, :3] = (Rz @ Ry @ Rx) @ _GL2CV
            poses[i, :3, 3] = t[i, :3]
            poses[i, 3, 3] = 1.0
        return poses

    # ------------------------------------------------------------------ sampling

    def __len__(self):
        return len(self.sequences)

    def _get_views(self, index, resolution, rng):
        seq = self.sequences[index]
        num_imgs = len(seq['stems'])
        valid_idxs = list(range(num_imgs))

        if self.frame_num > 16 and rng.random() < self.random_sample_thres:
            should_replace = len(valid_idxs) < self.frame_num
            idxs = list(rng.choice(valid_idxs, size=self.frame_num, replace=should_replace))
        else:
            anchor_idx = int(rng.integers(0, num_imgs))
            max_distance = int(self.max_distance / 8 * self.frame_num)
            start = max(0, anchor_idx - max_distance)
            end = min(num_imgs - 1, start + 2 * max_distance)
            start = max(0, end - 2 * max_distance)
            valid_range = np.arange(start, end + 1)

            if rng.random() < 0.5:
                should_replace = len(valid_range) < self.frame_num
                idxs = list(rng.choice(valid_range, self.frame_num, replace=should_replace))
            else:
                # Stratified: anchor + one pick per stratum.  num_additional is
                # frame_num-1 so that len(views) == frame_num exactly (the Hamlyn
                # frame_num+1 bug -- see CLAUDE.md "Known Issues" #5).
                pool = [v for v in valid_range if v != anchor_idx]
                num_additional = self.frame_num - 1
                if num_additional <= 0:
                    additional = []
                elif len(pool) >= num_additional:
                    strata = np.array_split(pool, num_additional)
                    additional = [rng.choice(s) for s in strata]
                elif pool:
                    additional = list(rng.choice(pool, num_additional, replace=True))
                else:
                    additional = [anchor_idx] * num_additional
                idxs = [anchor_idx] + list(additional)

        idxs = [int(i) for i in idxs]
        avg_idxs_diff = (max(idxs) - min(idxs)) / self.frame_num if self.frame_num > 1 else 0

        self.this_views_info = dict(scene=seq['group'], idxs=idxs)

        views = []
        for i in idxs:
            stem = seq['stems'][i]
            impath = osp.join(seq['img_dir'], stem)
            depthpath = osp.join(seq['depth_dir'], stem)

            rgb_image = np.array(Image.open(impath).convert('RGB'))

            # 8-bit code -> mm.  `floor(z)` so +0.5 lands on the bin centre; codes below
            # min_code are set to 0, which is what depthmap_to_camera_coordinates reads
            # as invalid downstream (the loader emits no valid_mask key of its own).
            code = np.array(Image.open(depthpath)).astype(np.float32)
            depthmap = code + KD_DEQUANT_OFFSET
            depthmap[code < self.min_code] = 0.0

            # Metric has no pose files; SLAM does.  Identity mirrors the Hamlyn path --
            # PointLoss regresses LOCAL points, so depth-only sequences still supervise.
            camera_pose = (np.eye(4, dtype=np.float32) if seq['poses'] is None
                           else seq['poses'][i].astype(np.float32))

            tissue_mask = (depthmap > 0).astype(np.float32)
            intrinsic_ = self.intrinsic.copy()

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
                label=seq['group'],
                instance=str(seq['idxs'][i]),
                avg_idxs_diff=avg_idxs_diff
            ))

        return views
