import torch
import torch.nn.functional as F
import torch.nn as nn
from typing import *
import math

from ..utils.geometry import homogenize_points, se3_inverse, depth_edge
from ..utils.alignment import align_points_scale

from care3r.data import __HIGH_QUALITY_DATASETS__
from care3r.data import __IMAGE_DATASETS__, __3D_DATASETS__, __SEG_DATASETS__, __CONTACT_DATASETS__
from care3r.data import __NO_CAMERA_LOSS_DATASETS__

import numpy as np

from ..models.mask_classification_loss import MaskClassificationLoss

# ---------------------------------------------------------------------------
# Some functions from MoGe
# ---------------------------------------------------------------------------

def weighted_mean(x: torch.Tensor, w: torch.Tensor = None, dim: Union[int, torch.Size] = None, keepdim: bool = False, eps: float = 1e-7) -> torch.Tensor:
    if w is None:
        return x.mean(dim=dim, keepdim=keepdim)
    else:
        w = w.to(x.dtype)
        return (x * w).mean(dim=dim, keepdim=keepdim) / w.mean(dim=dim, keepdim=keepdim).add(eps)

def _smooth(err: torch.FloatTensor, beta: float = 0.0) -> torch.FloatTensor:
    if beta == 0:
        return err
    else:
        return torch.where(err < beta, 0.5 * err.square() / beta, err - 0.5 * beta)

def angle_diff_vec3(v1: torch.Tensor, v2: torch.Tensor, eps: float = 1e-12):
    return torch.atan2(torch.cross(v1, v2, dim=-1).norm(dim=-1) + eps, (v1 * v2).sum(dim=-1))


# ---------------------------------------------------------------------------
# PointLoss: Scale-invariant Local Pointmap
# ---------------------------------------------------------------------------
class PointLoss(nn.Module):
    def __init__(self, local_align_res=4096, train_conf=False,
                 metric_mode=False, aleatoric_conf=False, aleatoric_alpha=0.2,
                 instr_weight=1.0, trim_quantile=1.0, trim_datasets=None,
                 normal_weight=1.0):
        super().__init__()
        # ── normal-smoothness weight ──────────────────────────────────────────────
        # `normal_loss` was folded into final_loss with an IMPLICIT coefficient of 1.0
        # and no knob anywhere, so the only term that penalises an incoherent surface
        # had never been tuned.  Measured 2026-09-18 it contributes ~2.4 % of the depth
        # term's magnitude (normal_loss 0.0010 vs local_pts_loss 0.0417), while our
        # clouds sit at 0.0365 % relative roughness against a FoundationStereo target
        # that is 0.0000 % -- i.e. we are not yet as smooth as our own supervision.
        # 1.0 is an EXACT no-op, so every historical config stays bit-identical.
        # `details['normal_loss']` keeps logging the UNWEIGHTED value (same convention
        # as `pts_geo`), so the number stays comparable across arms.
        self.normal_weight = float(normal_weight)
        # ── per-frame trimmed depth loss, for datasets whose depth GT is PSEUDO ──
        # Keep only the best `trim_quantile` fraction of each FRAME's valid pixels,
        # for samples whose dataset label is in `trim_datasets`.  1.0 is an exact
        # no-op (every existing config is bit-identical), and so is an empty/absent
        # trim_datasets.  See the block in forward() for the three design choices
        # that make this behave: rank by the CONF-FREE error, apply the mask AFTER
        # the aleatoric composition, and renormalise PER FRAME so the result is the
        # textbook trimmed mean rather than a silently 20 %-downweighted dataset.
        self.trim_quantile = float(trim_quantile)
        self.trim_datasets = tuple(trim_datasets) if trim_datasets else ()
        self.trim_active = self.trim_quantile < 1.0 and len(self.trim_datasets) > 0
        # instr_weight: relative weight of instrument pixels in
        # the depth loss, the cheap ablation the contact loss must beat. 1.0 is an
        # exact no-op, so every existing config is bit-identical.
        self.instr_weight = float(instr_weight)
        self.local_align_res = local_align_res
        self.criteria_local = nn.L1Loss(reduction='none')

        self.metric_mode = metric_mode
        # aleatoric_conf: VGGT/DUSt3R-style confidence-aware point loss
        # (conf * err - alpha * log(conf)), integrated into local_pts_loss.
        # The DenseHead already outputs conf = 1 + exp(logits) in [1, inf).
        # Pi3's original BCE binary-classifier conf term was removed 2026-10-05:
        # every run since the e2e-hybrid paradigm trains conf aleatorically.
        if train_conf and not aleatoric_conf:
            raise ValueError('train_conf=True requires aleatoric_conf=True '
                             '(the BCE confidence loss was removed)')
        self.aleatoric_conf = aleatoric_conf
        self.aleatoric_alpha = aleatoric_alpha
        self.train_conf = train_conf

    def prepare_ROE(self, pts, mask, target_size=4096):
        B, N, H, W, C = pts.shape
        output = []

        for i in range(B):
            valid_pts = pts[i][mask[i]]

            if valid_pts.shape[0] > 0:
                valid_pts = valid_pts.permute(1, 0).unsqueeze(0)  # (1, 3, N1)
                # NOTE: Is is important to use nearest interpolate. Linear interpolate will lead to unstable result!
                valid_pts = F.interpolate(valid_pts, size=target_size, mode='nearest')  # (1, 3, target_size)
                valid_pts = valid_pts.squeeze(0).permute(1, 0)  # (target_size, 3)
            else:
                valid_pts = torch.ones((target_size, C), device=valid_pts.device)

            output.append(valid_pts)

        return torch.stack(output, dim=0)

    def normal_loss(self, points, gt_points, mask):
        not_edge = ~depth_edge(gt_points[..., 2], rtol=0.03)
        mask = torch.logical_and(mask, not_edge)

        leftup, rightup, leftdown, rightdown = points[..., :-1, :-1, :], points[..., :-1, 1:, :], points[..., 1:, :-1, :], points[..., 1:, 1:, :]
        upxleft = torch.cross(rightup - rightdown, leftdown - rightdown, dim=-1)
        leftxdown = torch.cross(leftup - rightup, rightdown - rightup, dim=-1)
        downxright = torch.cross(leftdown - leftup, rightup - leftup, dim=-1)
        rightxup = torch.cross(rightdown - leftdown, leftup - leftdown, dim=-1)

        gt_leftup, gt_rightup, gt_leftdown, gt_rightdown = gt_points[..., :-1, :-1, :], gt_points[..., :-1, 1:, :], gt_points[..., 1:, :-1, :], gt_points[..., 1:, 1:, :]
        gt_upxleft = torch.cross(gt_rightup - gt_rightdown, gt_leftdown - gt_rightdown, dim=-1)
        gt_leftxdown = torch.cross(gt_leftup - gt_rightup, gt_rightdown - gt_rightup, dim=-1)
        gt_downxright = torch.cross(gt_leftdown - gt_leftup, gt_rightup - gt_leftup, dim=-1)
        gt_rightxup = torch.cross(gt_rightdown - gt_leftdown, gt_leftup - gt_leftdown, dim=-1)

        mask_leftup, mask_rightup, mask_leftdown, mask_rightdown = mask[..., :-1, :-1], mask[..., :-1, 1:], mask[..., 1:, :-1], mask[..., 1:, 1:]
        mask_upxleft = mask_rightup & mask_leftdown & mask_rightdown
        mask_leftxdown = mask_leftup & mask_rightdown & mask_rightup
        mask_downxright = mask_leftdown & mask_rightup & mask_leftup
        mask_rightxup = mask_rightdown & mask_leftup & mask_leftdown

        MIN_ANGLE, MAX_ANGLE, BETA_RAD = math.radians(1), math.radians(90), math.radians(3)

        loss = mask_upxleft * _smooth(angle_diff_vec3(upxleft, gt_upxleft).clamp(MIN_ANGLE, MAX_ANGLE), beta=BETA_RAD) \
                + mask_leftxdown * _smooth(angle_diff_vec3(leftxdown, gt_leftxdown).clamp(MIN_ANGLE, MAX_ANGLE), beta=BETA_RAD) \
                + mask_downxright * _smooth(angle_diff_vec3(downxright, gt_downxright).clamp(MIN_ANGLE, MAX_ANGLE), beta=BETA_RAD) \
                + mask_rightxup * _smooth(angle_diff_vec3(rightxup, gt_rightxup).clamp(MIN_ANGLE, MAX_ANGLE), beta=BETA_RAD)

        loss = loss.mean() / (4 * max(points.shape[-3:-1]))

        return loss

    def forward(self, pred, gt):
        batch_ids = gt['batch_idxs']
        if len(batch_ids) <= 0:
            B, N, H, W, _ = pred['local_points'].shape
            device = pred['local_points'].device
            details = dict()
            # Anchor ALL outputs to the loss so DDP doesn't complain about
            # unused parameters (e.g. conf_decoder / conf_head when no 3-D
            # data is present in the batch).
            final_loss = 0.0 * pred['local_points'].mean()
            if pred.get('metric_scale') is not None:
                final_loss = final_loss + 0.0 * pred['metric_scale'].mean()
            if self.train_conf and pred.get('conf') is not None:
                final_loss = final_loss + 0.0 * pred['conf'].mean()
            S_opt_local = torch.zeros(B, device=device)
            details['local_pts_loss'] = torch.tensor(0.0, device=device)
            details['normal_loss'] = torch.tensor(0.0, device=device)
            # DDP symmetry: the empty-batch branch MUST emit exactly the same
            # details keys as the real-batch branch, otherwise the per-key
            # accelerator.gather() in the trainer becomes asymmetric across ranks
            # (one GPU has a key, another doesn't) → NCCL collective mismatch →
            # 600s watchdog timeout. These gate conditions mirror the real branch
            # exactly: scale_loss iff metric_scale is present (a model property,
            # consistent across ranks), local_conf_loss iff train_conf.
            if pred.get('metric_scale') is not None:
                details['scale_loss'] = torch.tensor(0.0, device=device)
            if self.train_conf:
                details['local_conf_loss'] = torch.tensor(0.0, device=device)
                if self.aleatoric_conf:
                    # mirror the real-batch aleatoric branch's pts_geo key
                    details['pts_geo'] = torch.tensor(0.0, device=device)
            if self.instr_weight != 1.0:
                # gated on a constructor property -> identical across ranks
                details['instr_frac'] = torch.tensor(0.0, device=device)
            if self.trim_active:
                # gated on a constructor property -> identical across ranks
                details['trim_frac'] = torch.tensor(0.0, device=device)

        else:
            pred_local_pts = torch.index_select(pred['local_points'], dim=0, index=batch_ids)
            gt_local_pts = gt['local_points']
            valid_masks = gt['valid_masks']
            details = dict()
            final_loss = 0.0

            B, N, H, W, _ = pred_local_pts.shape

            weights_ = gt_local_pts[..., 2]
            weights_ = weights_.clamp_min(0.1 * weighted_mean(weights_, valid_masks, dim=(-2, -1), keepdim=True))
            weights_ = 1 / (weights_ + 1e-6)

            # alignment
            if self.metric_mode:
                # Metric mode (VGGT-Omega style): GT is already normalized to the
                # unit space in prepare_gt, predictions are NOT normalized. Compare
                # directly without solving a per-scene scale. S_opt=1 so the camera
                # loss (relative pose, scale-insensitive) receives a no-op scale.
                S_opt_local = torch.ones(B, device=pred_local_pts.device, dtype=pred_local_pts.dtype)
                aligned_local_pts = pred_local_pts
            else:
                with torch.no_grad():
                    xyz_pred_local = self.prepare_ROE(pred_local_pts.reshape(B, N, H, W, 3), valid_masks.reshape(B, N, H, W), target_size=self.local_align_res).contiguous()
                    xyz_gt_local = self.prepare_ROE(gt_local_pts.reshape(B, N, H, W, 3), valid_masks.reshape(B, N, H, W), target_size=self.local_align_res).contiguous()
                    xyz_weights_local = self.prepare_ROE((weights_[..., None]).reshape(B, N, H, W, 1), valid_masks.reshape(B, N, H, W), target_size=self.local_align_res).contiguous()[:, :, 0]

                    S_opt_local = align_points_scale(xyz_pred_local, xyz_gt_local, xyz_weights_local)
                    S_opt_local[S_opt_local <= 0] *= -1

                aligned_local_pts = S_opt_local.view(B, 1, 1, 1, 1) * pred_local_pts

            # local point loss
            local_pts_loss = self.criteria_local(aligned_local_pts[valid_masks].float(), gt_local_pts[valid_masks].float()) * weights_[valid_masks].float()[..., None]

            # Ranking key for the trimmed loss, captured HERE: the raw, CONF-FREE
            # per-pixel error (the same quantity that becomes details['pts_geo']).
            # It must not be taken after the aleatoric composition -- there
            # `conf*e - alpha*log(conf)` is small exactly where conf is small, i.e.
            # where the model has ALREADY flagged the pixel as untrustworthy, so
            # ranking by it would drop the confident-and-wrong pixels and keep the
            # ones we wanted to discount.  `weights_` (= 1/z) is deliberately kept
            # in: it makes the key a RELATIVE error, so trimming is not just
            # "throw away the far pixels".
            trim_rank = local_pts_loss.detach().mean(-1) if self.trim_active else None

            # conf loss
            if self.train_conf:
                pred_conf = torch.index_select(pred['conf'], dim=0, index=batch_ids)

                if self.aleatoric_conf:
                    # VGGT/DUSt3R confidence-aware loss: conf in [1,inf) weights
                    # the per-pixel error, regularized by -alpha*log(conf), and is
                    # integrated INTO local_pts_loss (no separate BCE term). Hard
                    # pixels learn low conf -> down-weighted; the log term keeps
                    # conf from collapsing to 1 everywhere.
                    # Clamp conf to a finite ceiling: DenseHead emits 1+exp(logits)
                    # which is unbounded, and conf*err can overflow during the
                    # end-to-end cold start before conf calibrates.
                    conf = pred_conf[valid_masks].float().clamp(min=1.0, max=1e3)
                    per_pixel = local_pts_loss.mean(-1, keepdim=True)     # [Nvalid,1] conf-free geometry err
                    # pts_geo: clean conf-free geometry error, for monitoring and
                    # best-model selection (the optimized local_pts_loss below can
                    # go negative via the -alpha*log(conf) reward and must NOT be
                    # used to rank checkpoints).
                    details['pts_geo'] = per_pixel.mean()
                    local_pts_loss = conf * per_pixel - self.aleatoric_alpha * torch.log(conf)
                    # record only the regularizer magnitude (for logging)
                    details['local_conf_loss'] = (-self.aleatoric_alpha * torch.log(conf)).mean()

            # ── Instrument-pixel weighting ───────────────
            # Applied AFTER the aleatoric composition, deliberately. Folding w into
            # the residual instead gives conf* = alpha/(w*e), hence
            # dL/de = conf*·w = alpha/e -- independent of w, i.e. an exact no-op at
            # the conf optimum. Scaling the composed loss keeps conf* = alpha/e and
            # scales the gradient by w, which is the intended semantics. It also
            # leaves details['pts_geo'] (computed above, unweighted) comparable
            # across arms, so best-model selection is not perturbed.
            # Normalization is PER FRAME: each frame's mean weight over its valid
            # pixels is forced back to 1, so this is a pure reallocation between
            # instrument and tissue pixels, not an overall boost for ESDContact
            # frames. Frames with no instrument pixels (the other 9 datasets, whose
            # instr_mask is all-False) get a mean weight of exactly 1 -> bit-identical.
            if self.instr_weight != 1.0:
                instr = gt.get('instr_mask')
                if instr is not None and instr.shape == valid_masks.shape:
                    w_instr = torch.ones(instr.shape, device=local_pts_loss.device,
                                         dtype=torch.float32)
                    w_instr[instr] = self.instr_weight
                    # Per-frame normalizer computed in closed form rather than via
                    # weighted_mean: its 1e-7 eps would leave a ~1e-7 relative drift
                    # on frames with NO instrument pixels. Here such a frame gets
                    # mean_w == 1.0 exactly, so the multiply is the identity and the
                    # other 9 datasets stay bit-identical to the pre-E1 code.
                    n_valid = valid_masks.float().sum(dim=(-2, -1), keepdim=True).clamp(min=1.0)
                    n_instr = (instr & valid_masks).float().sum(dim=(-2, -1), keepdim=True)
                    mean_w = 1.0 + (self.instr_weight - 1.0) * (n_instr / n_valid)
                    # instr_weight=0.0 ("learn tissue only") makes mean_w = 1 - n_instr/n_valid,
                    # which reaches 0 on a frame that is ENTIRELY instrument -> inf/nan.  The
                    # clamp is inert for every weight >= 1 (mean_w >= 1 there), so it changes
                    # no historical arm; it only makes the k<1 half of the axis usable.
                    mean_w = mean_w.clamp(min=1e-3)
                    w_instr = w_instr / mean_w
                    local_pts_loss = local_pts_loss * w_instr[valid_masks][..., None]
                    details['instr_frac'] = weighted_mean(instr.float(), valid_masks)
                else:
                    # keep the key set identical across ranks (see empty branch)
                    details['instr_frac'] = torch.zeros((), device=local_pts_loss.device)

            # ── per-frame trimmed loss for pseudo-depth datasets ────────────────
            # Hamlyn / StereoMIS / ESDContact carry FoundationStereo-derived depth,
            # not measured GT.  Its errors are heavy-tailed and spatially clustered
            # (a whole mismatched patch), which is not what a per-pixel prior can
            # model, so each such FRAME keeps only its best `trim_quantile` share of
            # valid pixels and drops the rest outright.
            #
            # Three deliberate choices, each of which is a trap if made the other way:
            #  1. Ranked by `trim_rank` (conf-free, captured before the aleatoric
            #     composition) -- see the note at its definition.
            #  2. The 0/1 mask multiplies the COMPOSED loss, exactly as instr_weight
            #     does, so conf* = alpha/e is untouched and the conf head still
            #     calibrates on the kept pixels.
            #  3. Renormalised PER FRAME by n_valid / n_kept.  This is not cosmetic:
            #     it makes each frame's contribution the mean over its KEPT pixels
            #     (the textbook trimmed mean).  Without it, a trimmed frame would
            #     also contribute ~20 % less total gradient, silently down-weighting
            #     the very datasets under test and confounding "trimming helped"
            #     with "less Hamlyn helped".
            # A frame from a non-listed dataset gets weight exactly 1.0 everywhere,
            # so the other datasets stay bit-identical to the pre-trim code.
            # NB details['pts_geo'] is computed BEFORE this (and before instr_weight),
            # so best-model selection stays comparable with every historical run.
            if self.trim_active:
                sel = torch.tensor(
                    [d in self.trim_datasets for d in gt['dataset_names']],
                    device=local_pts_loss.device, dtype=torch.bool)
                n_valid = valid_masks.reshape(B, N, -1).sum(-1)                  # [B,N]
                if sel.any():
                    err = torch.full((B, N, H, W), float('inf'),
                                     device=local_pts_loss.device, dtype=torch.float32)
                    err[valid_masks] = trim_rank
                    # k-th smallest per frame; invalid pixels sort last as +inf.
                    n_keep = torch.ceil(n_valid.float() * self.trim_quantile).long().clamp(min=1)
                    srt, _ = err.reshape(B, N, -1).sort(dim=-1)
                    thr = srt.gather(-1, (n_keep - 1).unsqueeze(-1)).squeeze(-1)  # [B,N]
                    # `<=` keeps ties, so n_kept can exceed n_keep; the normaliser
                    # below uses the ACTUAL count, which keeps it an exact trimmed mean.
                    keep = (err <= thr[..., None, None]) & valid_masks
                    keep = torch.where(sel.view(B, 1, 1, 1), keep, valid_masks)
                else:
                    keep = valid_masks
                n_kept = keep.reshape(B, N, -1).sum(-1)                           # [B,N]
                w_trim = keep.float() * (n_valid.float()
                                         / n_kept.float().clamp(min=1.0)).view(B, N, 1, 1)
                local_pts_loss = local_pts_loss * w_trim[valid_masks][..., None]
                # fraction of valid pixels actually dropped -- the tell that the
                # trimming is live.  ~0.2 * (share of the batch from listed datasets).
                details['trim_frac'] = 1.0 - (n_kept.sum().float()
                                              / n_valid.sum().float().clamp(min=1.0))

            final_loss += local_pts_loss.mean()
            details['local_pts_loss'] = local_pts_loss.mean()

            # normal loss
            normal_batch_id = [i for i in range(len(gt['dataset_names'])) if gt['dataset_names'][i] in __HIGH_QUALITY_DATASETS__]
            if len(normal_batch_id) == 0:
                normal_loss =  0.0 * aligned_local_pts.mean()
            else:
                normal_loss = self.normal_loss(aligned_local_pts[normal_batch_id], gt_local_pts[normal_batch_id], valid_masks[normal_batch_id])
                final_loss += normal_loss.mean() * self.normal_weight
            details['normal_loss'] = normal_loss.mean()

            if 'metric_scale' in pred and pred['metric_scale'] is not None: #pred['metric_scale'] should be shape [B, 1]
                pred_metric_scale = torch.index_select(pred['metric_scale'], dim=0, index=batch_ids)
                # The scale head is only trained in metric mode (DA3-FT, the one
                # non-metric run, has no scale head): normalize_pred is skipped so
                # S_opt=1 and the target is the STATIONARY mm scale = gt['norm_factor'].
                if not self.metric_mode:
                    raise ValueError('a metric_scale head requires metric_mode=True')
                S_gt = gt['norm_factor'].unsqueeze(1)
                valid_s = S_gt > 0

                S_gt = torch.log(S_gt.clamp(min=1e-6))
                S_pred = torch.log(pred_metric_scale)

                scale_loss = self.criteria_local(S_pred[valid_s].float(), S_gt[valid_s].float())
                final_loss += scale_loss.mean() * 0.1
                details['scale_loss'] = scale_loss.mean() * 0.1

        return final_loss, details, S_opt_local

# ---------------------------------------------------------------------------
# CameraLoss: Affine-invariant Camera Pose
# ---------------------------------------------------------------------------
class CameraLoss(nn.Module):
    def __init__(self, alpha=100):
        super().__init__()
        self.alpha = alpha

    def rot_ang_loss(self, R, Rgt, eps=1e-6):
        """
        Args:
            R: estimated rotation matrix [B, 3, 3]
            Rgt: ground-truth rotation matrix [B, 3, 3]
        Returns:
            R_err: rotation angular error
        """
        residual = torch.matmul(R.transpose(1, 2), Rgt)
        trace = torch.diagonal(residual, dim1=-2, dim2=-1).sum(-1)
        cosine = (trace - 1) / 2
        R_err = torch.acos(torch.clamp(cosine, -1.0 + eps, 1.0 - eps))  # handle numerical errors and NaNs
        return R_err.mean()         # [0, 3.14]

    def forward(self, pred, gt, scale):
        batch_ids = gt['batch_idxs']
        gt_pose = gt.get('camera_poses')
        # Items without usable pose GT (see datasets.__NO_CAMERA_LOSS_DATASETS__) leave the
        # camera loss here; `camera_poses` and `scale` are 3-D-item-aligned like
        # `pose_supervised`.  Dropping every item falls through to the zero branch below,
        # which emits the same keys, so a rank that drew only such items stays DDP-symmetric.
        keep = gt.get('pose_supervised')
        if keep is not None and len(batch_ids) > 0 and not bool(keep.all()):
            batch_ids, gt_pose, scale = batch_ids[keep], gt_pose[keep], scale[keep]
        # N<2 has no off-diagonal frame pairs: ~eye(N) selects zero elements and
        # huber_loss/.mean() over an empty tensor returns NaN. Single-frame
        # batches (image_num_range starting at 1) hit this. Anchor to a zero
        # loss in that case (no relative pose to supervise).
        if len(batch_ids) <= 0 or pred['camera_poses'].shape[1] < 2:
            trans_loss =  pred['camera_poses'].mean() * 0.0
            rot_loss = pred['camera_poses'].mean() * 0.0
        else:
            pred_pose = torch.index_select(pred['camera_poses'], dim=0, index=batch_ids)

            B, N, _, _ = pred_pose.shape

            pred_pose_align = pred_pose.clone()
            pred_pose_align[..., :3, 3] *=  scale.view(B, 1, 1)

            pred_w2c = se3_inverse(pred_pose_align)
            gt_w2c = se3_inverse(gt_pose)

            pred_w2c_exp = pred_w2c.unsqueeze(2)
            pred_pose_exp = pred_pose_align.unsqueeze(1)

            gt_w2c_exp = gt_w2c.unsqueeze(2)
            gt_pose_exp = gt_pose.unsqueeze(1)

            pred_rel_all = torch.matmul(pred_w2c_exp, pred_pose_exp)
            gt_rel_all = torch.matmul(gt_w2c_exp, gt_pose_exp)

            mask = ~torch.eye(N, dtype=torch.bool, device=pred_pose.device)

            t_pred = pred_rel_all[..., :3, 3][:, mask, ...]
            R_pred = pred_rel_all[..., :3, :3][:, mask, ...]

            t_gt = gt_rel_all[..., :3, 3][:, mask, ...]
            R_gt = gt_rel_all[..., :3, :3][:, mask, ...]

            trans_loss = F.huber_loss(t_pred, t_gt, reduction='mean', delta=0.1)

            rot_loss = self.rot_ang_loss(
                R_pred.reshape(-1, 3, 3),
                R_gt.reshape(-1, 3, 3)
            )

        total_loss = self.alpha * trans_loss + rot_loss

        return total_loss, dict(trans_loss=trans_loss, rot_loss=rot_loss)


# ---------------------------------------------------------------------------
# Bilinear point sampling on a local pointmap (shared by the contact and blade terms)
# ---------------------------------------------------------------------------
def sample_pointmap(local_pts, uv):
    """Bilinearly sample local pointmap at pixel coords.
    local_pts: [M, H, W, 3]  (M = B*N flattened)
    uv:        [M, P, 2]     pixel (x, y) in that frame's grid
    returns:   [M, P, 3]
    """
    M, H, W, _ = local_pts.shape
    grid = uv.clone().float()
    grid[..., 0] = grid[..., 0] / max(W - 1, 1) * 2 - 1   # x -> [-1,1]
    grid[..., 1] = grid[..., 1] / max(H - 1, 1) * 2 - 1   # y -> [-1,1]
    grid = grid.view(M, -1, 1, 2)                          # [M, P, 1, 2]
    feat = local_pts.permute(0, 3, 1, 2)                   # [M, 3, H, W]
    out = F.grid_sample(feat, grid, mode='bilinear', align_corners=True,
                        padding_mode='border')             # [M, 3, P, 1]
    return out[..., 0].permute(0, 2, 1)                    # [M, P, 3]


# ---------------------------------------------------------------------------
# ContactPlaneLoss (SKELETON): local-tissue-plane / point-to-plane formulation.
# ---------------------------------------------------------------------------
class ContactPlaneLoss(nn.Module):
    """
    Correct ONLY the tip's depth against a reliable LOCAL TISSUE PLANE; never anchor
    to the (wrong) main-view tip depth. Design settled 2026-07-09 after the sparse
    ContactLoss failed the leakage-free CV (un-anchored hover hinge -> runaway
    over-separation -> negative cross-clip transfer). See [[contact-loss-implementation]].

    Per ESDContact frame:
      - sample a dense ANNULUS of the model pointmap around the tip = local tissue
        neighbourhood (reliable geometry), DETACH it -> the plane is a FIXED target,
        so gradients flow only into the tip (non-circular; the wrong tip depth is
        never used as its own supervision);
      - least-squares fit a plane (centroid + normal) to the ring;
      - constrain the tip's SIGNED perpendicular distance to that plane:
          contact (state==contact):          relu(dist) -> 0       (tip on or inside surface)
            or dist -> 0 with stereo_contact_mode='symmetric' (historical control).
          hover   (state==hover, d_side ok):  dist -> d_side_unit   (tip floats above),
            inside a +/-eps dead-band -> a BOUNDED two-sided target, NOT the unbounded
            one-sided hinge that blew up before.
      Point-to-plane (not Z-diff) avoids tissue-slope bias.

    Ring construction (completed 2026-07-26): the annulus is restricted to TISSUE
    using the GT instrument mask (`gt['instr_mask']`, emitted by ESDStereoDataset at
    the post-transform grid), then a robust refit drops samples whose residual exceeds
    3x the median (specular/mask-miss outliers). Without this the ring lands on the
    thin knife near the tip, which is NEARER than tissue and drags the fitted plane
    toward the tip — weakening the contact signal and making it partly circular.
    Frames with fewer than `min_ring_pts` tissue samples are gated out.

    Remaining ideas (not done): propagate the hover target from the nearest annotated
    point to the whole ring; tune hover_eps / ring radii.
    DDP-safe: both branches always emit {contact_plane_loss, hover_plane_loss}; gate
    VALUES via float masks, never keys; anchor with 0.0*tip.mean().
    """
    HOVER, NEAR, CONTACT, UNKNOWN = 0, 1, 2, 255

    def __init__(self, huber_delta=0.1, hover_eps=0.2,
                 ring_r_in=0.03, ring_r_out=0.08, n_ang=16, min_planar_sv=1e-4,
                 min_ring_pts=6, instr_tol=1e-3,
                 hover_stab_delta=0.0, hover_floor_mm=0.0,
                 mono_hover_margin=0.0, stereo_contact_mode='one_sided'):
        super().__init__()
        if stereo_contact_mode not in ('one_sided', 'symmetric'):
            raise ValueError(f"Unknown stereo_contact_mode: {stereo_contact_mode!r}")
        self.stereo_contact_mode = stereo_contact_mode
        # hover_stab_delta: PLANE-STABILITY GATE.  0.0 == EXACT no-op (the historical
        # behaviour; the probe is not even computed).  Set to e.g. 0.05 to re-fit the
        # plane at (1 +/- 5%) ring radius and drop the frame's HOVER term when the
        # resulting tip-to-plane distance moves by more than the dead band already
        # declared on that frame's target (`hover_eps * |target|`).
        #
        # Why this gate is needed, measured 2026-09-16 on 165 hover frames (629c1 +
        # 714c2, GT pointmap, 448x288 grid, ring scaled over the realistic aug_focal
        # span 0.90-1.00): the MEDIAN frame moves only 0.020 mm, i.e. 46x inside the
        # +/-0.92 mm dead band -- so the ring-radius ambiguity is a non-issue for a
        # typical frame and this gate will not touch it.  The TAIL is the problem:
        # 3.0% of hover frames move by more than 1 mm and 1.8% by more than 3 mm (max
        # 13.2 mm).  Those are frames whose ring straddles a depth discontinuity (the
        # second instrument, a tissue edge, a mask miss), so the least-squares plane
        # is ill-conditioned and flips when nudged.  `huber_delta=0.1` is LINEAR past
        # 0.1 mm, so each of them injects a full-size, essentially arbitrary gradient
        # into the tip.  Neither existing gate catches them: `min_ring_pts` and
        # `min_planar_sv` both ask "is there enough spread", never "is this plane
        # stable", and `planar_ok` measured 100% pass on three clips.
        #
        # HOVER ONLY, deliberately.  Contact frames showed no tail at all (max spread
        # 0.033 mm) because the ring hugs the tissue when the tip is on it; and their
        # target is 0, so a target-relative threshold would be degenerate and gate
        # every frame.
        #
        # NB the measurement used GT depth.  The loss fits the MODEL's pointmap, which
        # carries ~0.195% per-pixel jitter, so the real tail is worse, not better.
        self.hover_stab_delta = float(hover_stab_delta)
        self.huber_delta = huber_delta
        self.hover_eps = hover_eps            # dead-band, fraction of the hover target
        # hover_floor_mm (2026-09-18): an ORDINAL barrier ADDED alongside the metric hover
        # term.  0.0 == EXACT no-op.
        #
        # Why.  The target and FS's own geometry are two independent estimates of the SAME
        # quantity (tip -> ring-plane perpendicular distance, same ring, same frame), and
        # they disagree by a median 52 % of the target -- flat across every distance bin
        # (0.60 / 0.53 / 0.51 / 0.49 / 0.53 for targets of <1 / 1-2 / 2-3 / 3-5 / >5 mm,
        # n=762 hover frames).  We cannot adjudicate which is right.  But the disagreement
        # is only a problem where we ask for a NUMBER.  Measured on the same frames:
        #
        #   target      FS confuses it with contact      |FS - target|
        #   < 1 mm              78.1 %                       0.43 mm
        #   1-2 mm              55.8 %                       0.75 mm
        #   2-3 mm              35.3 %                       1.26 mm
        #   3-5 mm              31.8 %                       1.88 mm
        #   > 5 mm              22.0 %                       3.72 mm
        #
        # The two columns run opposite ways: near frames NEED the supervision and the two
        # views AGREE there; far frames need it least and the views disagree most.  So every
        # hover frame additionally gets the one-sided BARRIER `relu(hover_floor_mm - signed)`:
        # "be at least this far out", with no millimetre claim of its own.  It is silent on
        # frames that already clear the floor and fires only on the ~27 % where the model puts
        # the tip inside contact range, which is exactly where the label is trusted.
        # The variant that REPLACED the metric term on far frames was measured and rejected
        # (2026-09-18): SEP 2.349 -> 0.446, dAUC -0.105 on 0/4 clips, and 5x the weight made
        # it worse -- a design error, not a tuning failure.  Only the additive form survives.
        # Bounded by construction (zero loss AND zero gradient once satisfied), unlike the
        # unbounded hinge that caused runaway over-separation in the sparse formulation.
        #
        # 1.04 mm = the contact set's p90; Youden J on the same data independently picks
        # 1.18 and the contact p95 picks 1.24, so the choice inside 1.0-1.25 is immaterial.
        self.hover_floor_mm = float(hover_floor_mm)
        # E2 mono ordinal supervision in CARE3R's normalized point units.  The
        # fixed value is calibrated from stereo training statistics (1.04 mm divided
        # by the median scene norm factor), not from a mono validation clip.
        self.mono_hover_margin = float(mono_hover_margin)
        self.min_planar_sv = min_planar_sv    # min in-plane spread for a valid plane
        self.min_ring_pts = min_ring_pts      # min TISSUE ring samples to trust a plane
        self.instr_tol = instr_tol            # max bilinear instrument weight allowed
        # Unit annulus offsets (two concentric rings) as fractions of min(H, W).
        ang = torch.linspace(0, 2 * torch.pi, n_ang + 1)[:-1]
        rings = [torch.stack([torch.cos(ang), torch.sin(ang)], -1) * r
                 for r in (ring_r_in, ring_r_out)]
        self.register_buffer('_offsets', torch.cat(rings, 0))    # [2*n_ang, 2]

    def _ring_points(self, flat, tip_uv, H, W, instr, scale=1.0):
        """Annulus of pointmap 3-D samples around the tip, restricted to TISSUE.

        instr: [M,H,W] bool GT instrument mask (same grid as the pointmap).
        scale: multiplies both radii; 1.0 (the default) is the historical behaviour.
        Only the stability probe passes anything else.
        Returns (ring3d [M,R,3], w [M,R]) where w=1 only for ring samples that are
        in-bounds AND not on the instrument. Weighting (instead of dropping) keeps
        the tensor shape fixed for batching.
        """
        off = self._offsets.to(tip_uv) * (float(min(H, W)) * float(scale))   # [R,2] px
        ring_uv = tip_uv[:, None, :] + off[None, :, :]          # [M,R,2]
        ring3d = sample_pointmap(flat, ring_uv)    # [M,R,3]

        x = ring_uv[..., 0]
        y = ring_uv[..., 1]
        inb = (x >= 0) & (x <= W - 1) & (y >= 0) & (y <= H - 1)
        # Sample the instrument mask with the SAME bilinear kernel used for the
        # pointmap: a sample whose 2x2 neighbourhood touches the instrument is
        # CONTAMINATED even when its rounded pixel is tissue (nearest-neighbour
        # testing left 48deg of plane-normal error in the unit test).
        M = flat.shape[0]
        grid = ring_uv.clone().float()
        grid[..., 0] = grid[..., 0] / max(W - 1, 1) * 2 - 1
        grid[..., 1] = grid[..., 1] / max(H - 1, 1) * 2 - 1
        instr_f = instr.reshape(M, 1, H, W).to(ring3d.dtype)
        on_instr = F.grid_sample(instr_f, grid.view(M, -1, 1, 2), mode='bilinear',
                                 align_corners=True, padding_mode='border')
        on_instr = on_instr[:, 0, :, 0]                          # [M,R] in [0,1]
        w = inb.float() * (on_instr < self.instr_tol).float()
        return ring3d, w

    @staticmethod
    def _fit_plane(pts, w, eps=1e-8):
        """Weighted least-squares plane fit. pts [M,R,3], w [M,R] -> (centroid, normal,
        lam) with lam [M,3] ascending eigenvalues of the weighted covariance."""
        sw = w.sum(1, keepdim=True).clamp(min=eps)               # [M,1]
        centroid = (w[..., None] * pts).sum(1) / sw              # [M,3]
        # Zero-weight rows vanish. w is BINARY here so w^2 == w and this is the exact
        # weighted covariance (would need sqrt(w) for general weights).
        centered = (pts - centroid[:, None, :]) * w[..., None]
        cov = torch.einsum('mri,mrj->mij', centered, centered) / sw[:, :, None]
        cov = cov + eps * torch.eye(3, device=pts.device, dtype=pts.dtype)[None]
        lam, evec = torch.linalg.eigh(cov)                       # ascending
        normal = evec[..., 0]                                    # smallest-variance dir
        return centroid, normal, lam


    def _plane_at(self, flat, tip_uv, H, W, instr, scale=1.0):
        """Ring -> robust refit -> oriented plane.  Factored out of forward() so the
        stability probe re-fits through the IDENTICAL code path at a different radius;
        a second, hand-copied fit would be free to drift from the real one."""
        ring3d, w = self._ring_points(flat, tip_uv, H, W, instr, scale=scale)
        # The plane is a FIXED reference: detach so gradients reach ONLY the tip
        # (never "fix" the tip by dragging the tissue — that would be circular).
        ring3d = torch.nan_to_num(ring3d).detach()
        w = w.detach()

        centroid, normal, lam = self._fit_plane(ring3d, w)
        # Robust refit: drop ring samples far off the first plane (residual >
        # 3x median), which removes instrument/specular outliers the mask missed.
        r = ((ring3d - centroid[:, None, :]) * normal[:, None, :]).sum(-1).abs()
        big = r.max().detach() + 1.0
        r_masked = torch.where(w > 0, r, big)
        med = r_masked.median(dim=1, keepdim=True).values.clamp(min=1e-6)
        w2 = w * (r <= 3.0 * med).float()
        enough = (w2.sum(1) >= self.min_ring_pts).float()
        w2 = torch.where(enough[:, None] > 0, w2, w)     # keep 1st fit if too few
        centroid, normal, lam = self._fit_plane(ring3d, w2)
        normal = normal * torch.where(normal[:, 2:3] > 0, -1.0, 1.0)  # toward camera(-Z)
        return centroid, normal, lam, w2

    def _details(self, contact_loss, hover_loss, unstable_frac,
                 floor_loss=None, mono_hover_loss=None):
        """DDP rule (fixed metric keys across ranks): every return path must emit the SAME
        key set, and the extra key is gated on a CONSTRUCTOR property -- identical on
        every rank -- never on data."""
        d = dict(contact_plane_loss=contact_loss, hover_plane_loss=hover_loss)
        if self.hover_stab_delta > 0:
            d['hover_unstable_frac'] = unstable_frac
        if self.hover_floor_mm > 0:
            d['hover_floor_loss'] = contact_loss * 0.0 if floor_loss is None else floor_loss
        if self.mono_hover_margin > 0:
            d['mono_hover_ordinal_loss'] = (
                contact_loss * 0.0 if mono_hover_loss is None else mono_hover_loss)
        return d

    def forward(self, pred, gt):
        batch_ids = gt['batch_idxs']
        if len(batch_ids) <= 0 or 'contact_state' not in gt:
            zero = 0.0 * pred['local_points'].mean()
            return zero, self._details(zero, zero, zero)

        local_pts = torch.index_select(pred['local_points'], 0, batch_ids)  # [B,N,H,W,3]
        B, N, H, W, _ = local_pts.shape
        M = B * N
        flat = local_pts.reshape(M, H, W, 3)

        state = gt['contact_state'].reshape(M)
        tip_uv = gt['tip_uv'].reshape(M, 2)
        tip_valid = gt['tip_valid'].reshape(M).float()
        d_side_unit = gt['d_side_unit'].reshape(M, -1)          # [M,K]
        d_side_valid = gt['d_side_valid'].reshape(M, -1).float()
        nearest = gt['nearest_idx'].reshape(M)                  # [M]

        tip3d = sample_pointmap(flat, tip_uv[:, None, :])[:, 0, :]  # [M,3] grad on

        # Ring restricted to TISSUE via the GT instrument mask (fallback: whole annulus).
        instr = gt.get('instr_mask')
        instr = (instr.reshape(M, H, W) if instr is not None
                 else torch.zeros((M, H, W), dtype=torch.bool, device=flat.device))

        try:
            centroid, normal, lam, w2 = self._plane_at(flat, tip_uv, H, W, instr)
        except Exception:
            zero = 0.0 * tip3d.mean()
            return zero, self._details(zero, zero, zero)
        # valid plane = enough tissue ring samples AND real in-plane spread
        planar_ok = ((w2.sum(1) >= self.min_ring_pts) &
                     (lam[:, 1].clamp(min=0).sqrt() > self.min_planar_sv)).float()

        # signed perpendicular tip-to-plane distance (unit space)
        signed = ((tip3d - centroid) * normal).sum(-1)

        is_contact = (state == self.CONTACT).float() * tip_valid * planar_ok
        is_hover = (state == self.HOVER).float() * tip_valid * planar_ok

        # The default barrier permits tissue compression.  The symmetric stereo
        # control restores the historical target without changing mono supervision.
        contact_residual = (signed if self.stereo_contact_mode == 'symmetric'
                            else torch.relu(signed))
        contact_per = F.huber_loss(contact_residual, torch.zeros_like(signed),
                                   reduction='none', delta=self.huber_delta)
        contact_plane_loss = weighted_mean(contact_per, is_contact)

        # hover: dist -> d_side_unit[nearest], inside a +/- eps dead-band (bounded)
        idx = nearest.clamp(min=0)
        target = d_side_unit.gather(1, idx[:, None]).squeeze(1)   # [M]
        tvalid = d_side_valid.gather(1, idx[:, None]).squeeze(1) * (nearest >= 0).float()
        resid = signed - target
        band = torch.sign(resid) * torch.relu(resid.abs() - self.hover_eps * target.abs())
        hover_per = F.huber_loss(band, torch.zeros_like(band),
                                 reduction='none', delta=self.huber_delta)

        # Plane-stability gate (see __init__).  Re-fit at (1 -/+ delta) ring radius and
        # drop the frame's hover term if the tip-to-plane distance moves by more than
        # the dead band we already declared on this target.  Purely a 0/1 WEIGHT: it
        # carries no gradient (comparisons are not differentiable) and the probe runs
        # on tip3d.detach(), so enabling it cannot change what the tip receives on the
        # frames it keeps -- only which frames are kept.
        stable = torch.ones_like(signed)
        if self.hover_stab_delta > 0:
            tipd = tip3d.detach(); sd = signed.detach()
            jitter = torch.zeros_like(sd)
            for sc in (1.0 - self.hover_stab_delta, 1.0 + self.hover_stab_delta):
                try:
                    c_p, n_p, _, _ = self._plane_at(flat, tip_uv, H, W, instr, scale=sc)
                except Exception:
                    continue                      # probe failed -> treat as no movement
                jitter = torch.maximum(jitter, (((tipd - c_p) * n_p).sum(-1) - sd).abs())
            stable = (jitter <= self.hover_eps * target.abs()).float()
        hover_w = is_hover * tvalid * stable

        # Metric / ordinal split (see __init__).  Both thresholds are in MILLIMETRES while
        # everything inside this loss is in unit space, so they go through the scene's own
        # norm_factor [B] -> [M].  Getting that conversion wrong is silent: the gate would
        # simply select the wrong frames and nothing would error.
        hover_floor_loss = 0.0 * tip3d.mean()
        if self.hover_floor_mm > 0:
            nf = gt.get('norm_factor')
            if nf is None:
                nf_m = torch.ones_like(signed)
            else:
                nf_m = nf.reshape(B, 1).expand(B, N).reshape(M).to(signed.dtype).clamp(min=1e-6)
            floor_u = self.hover_floor_mm / nf_m
            # BARRIER: zero loss and zero gradient once the tip is past the floor.  Nothing
            # is taken away from the metric term -- every hover frame keeps it AND gets the
            # barrier.  The alternative (drop the metric term on far frames) was measured on
            # 2026-09-18 and is a design error, not a tuning failure: it cut the contact
            # term's work ~5x (SEP 2.349 -> 0.446) for dAUC -0.105 on 0/4 clips, and raising
            # its weight 5x made it worse still.
            fl = torch.relu(floor_u - signed)
            floor_per = F.huber_loss(fl, torch.zeros_like(fl),
                                     reduction='none', delta=self.huber_delta)
            hover_floor_loss = weighted_mean(floor_per, hover_w) + 0.0 * tip3d.mean()
        hover_plane_loss = weighted_mean(hover_per, hover_w)

        anchor0 = 0.0 * tip3d.mean()
        contact_plane_loss = contact_plane_loss + anchor0
        hover_plane_loss = hover_plane_loss + anchor0
        total = contact_plane_loss + hover_plane_loss + hover_floor_loss
        # Fraction of otherwise-ACTIVE hover frames the gate removed.  Logged because
        # a gate that silently eats most of the supervision looks identical in the loss
        # curve to one that eats none; the measurement predicts ~3-10%.
        active = is_hover * tvalid
        unstable = ((active * (1.0 - stable)).sum() / active.sum().clamp(min=1.0)) + anchor0
        return total, self._details(contact_plane_loss, hover_plane_loss, unstable,
                                    hover_floor_loss)


class BladeMonotonicLoss(nn.Module):
    """The blade reaches AWAY from the camera, so its depth must never come back.

    Proposed by the user 2026-09-18 after reading the depth maps: on the hover frames the
    blade darkens again near the tip, i.e. the last stretch bends back toward the camera.

    PREMISE, measured on FoundationStereo before writing any of this (1187 frames, 11 clips,
    uniform arc-length bins, mask extended by FS depth):
        tip dip  median +0.69 mm,  p10 +0.15 mm
        frames with dip < 0        9.7 %
        frames with dip < -1 mm    7.9 %
    So the constraint is true for ~92 % of frames at a 1 mm tolerance.  The exceptions are
    concentrated in three clips (702c1 22.9 %, 724c1 19.1 %, 731c1 45.8 %) and 731c1 is the
    clip whose instrument pixels are 37.7 % INVALID in FS -- there it is FS that is broken,
    not the geometry.  Hence a tolerance rather than a hard constraint.

    WHAT IT CATCHES, on the six figure frames (dip in mm, negative = bends back):
        FS          +1.08 +1.06 +0.94 +1.21 +0.64 +0.53     never
        stage 1     +0.96 +1.02 +0.46 +8.16 +0.80 +0.95     never
        Pi3         +0.49 +0.49 +0.42 +0.96 +0.49 +0.51     never
        contact ON  +0.10 +1.27 +0.44 +8.51 -15.71 -14.41   twice, hugely
        W1 REL      +0.95 +1.06 +0.57 +3.35  -6.20  -5.17   twice, 2.5x smaller
    Only the contact-trained arms do it, so it is an artefact of this loss family, and REL
    reduced it without removing it.  The residual is 5-6 mm against an FS noise floor of
    ~0.7 mm, so a 1 mm tolerance separates them cleanly.

    IMPLEMENTATION NOTES, three of which are the difference between working and silently not:

    * UNIFORM bins in arc length, never quantile bins.  A first attempt binned by quantile
      (equal pixel count per bin); because the blade is wide at the base and narrow at the
      tip, the last bin then spanned the longest physical stretch and averaged the tip with
      the shaft below it -- which reported "0.0 % violation, nothing to fix" on exactly the
      frames that dip by 6 mm.
    * The reference is DETACHED.  The violation is `running_max - z`, and lowering the
      running max would satisfy it just as well as raising the dipped bin -- i.e. the loss
      could flatten the shaft instead of lifting the tip.  Detaching leaves only the
      intended correction, the same discipline ContactPlaneLoss uses for its ring plane.
    * Each bin's depth is the MEAN over its pixels, so the gradient is spread over the whole
      bin rather than concentrated the way ContactPlaneLoss's single tip sample is.

    The axis (PCA of the mask's pixel coordinates) and the binning carry no gradient -- they
    depend on the mask, not on the prediction -- so the only path is through the per-bin mean.
    Mask extension was ABLATED and is not needed: annotated-mask-only gives -15.75 / -6.26
    against the extended mask's -15.71 / -6.20.
    DDP: always emits {blade_mono_loss, blade_mono_px, blade_mono_z}; gated by VALUE, never by key.

    BLINDNESS OF THE cummax REFERENCE, and why `ref='line'` exists (measured 2026-09-19 on
    ctv2_main, 718 frames of 714c2, after the patch-16 eval fix):

        barrier violation > 0.05 mm      10.4 % of frames   (contact frames: 0.8 %)
        tip below the shaft's own line   30.5 % of frames
        correlation between the two      +0.30

    The barrier is `relu(cummax(z) - z - tol)`, which fires only when a bin comes back
    BELOW some earlier bin.  A blade whose profile rises monotonically from shaft to tip
    -- which is the normal case -- has `cummax(z) == z` everywhere, so the term is
    `relu(-tol) = 0` with EXACTLY ZERO GRADIENT, however badly the tip is bent.  It
    catches absolute retreat; it cannot see a tip that merely rises more slowly than the
    shaft implies.  That is the residual the user spotted in the point clouds: the tip
    still tilts toward the camera relative to the shaft by a median 0.67 mm while the
    barrier reports nothing at all on 89.6 % of frames.

    This also reinterprets the training log: `blade_mono_loss` falling from 0.0019 to
    0.0001 over the first epochs is NOT "the constraint is satisfied and stops" -- it is
    the term failing to see the dominant deformation mode from the start.

    `ref='line'` replaces the reference with a least-squares line fitted to the shaft bins
    and extrapolated over the tip, scoring only the tip bins.  Same one-sided relu, same
    tolerance semantics, same translation invariance (a linear fit is a linear functional
    of zb, so `ref - zb` is unchanged by a constant shift).  It does assume the shaft is
    locally straight; a genuinely curved blade will register some violation, which is why
    the tolerance is not zero and why the shaft bins are excluded from the scored set.

    FS-REFERENCE (`ref='fs'`, added 2026-09-20).  Both references above are SELF-
    referential: they ask the tip to be consistent with the arm's own shaft, so any blade
    shape that is internally consistent satisfies them.  `ctv2_monoline` (ref='line')
    closed the negative side -- hover p05 +0.10 mm, frac<-1mm 0.008, the best of any arm
    -- and left the POSITIVE side open: `tip_excess_anatomy.py` puts W5's blade a median
    +2.36 mm ABOVE FS at 60-80 % of its length, a whole-blade bend that no self-reference
    can see because the shaft bends with it.

    This reference is FS's own binned profile, so it is external and two-sided.  Three
    choices matter:

    * SHAFT-CENTRED, so the term constrains SHAPE only.  FS and this model disagree on
      absolute scale by up to 4x, and under REL (`instr_weight=0.0`) the blade has no
      depth anchor at all, so an uncentred difference would be dominated by a translation
      the model is not being asked to fix -- and an uncentred pull toward FS would
      reinstate the depth supervision REL exists to remove, making the arm a confounded
      two-variable change rather than an ablation.
    * TWO-SIDED (`|ref - z| - tol`), unlike cummax/line.  A one-sided version here would
      be `ref='line'` with a different reference curve and could not touch the +2.36 mm.
    * FS's INVALID instrument pixels are excluded from the reference's per-bin mean but
      NOT from the bin edges.  FS's instrument pixels are 37.7 % invalid on 731c1 and
      unproject to z=0; averaging those into a bin would drag the reference toward the
      camera by an arbitrary amount.  Binning both profiles on edges derived from the
      same full mask is what makes a per-bin difference meaningful at all.

    The reference is detached, which is NOT the 2026-09-18 detached-reference bug: that
    bug detached a reference computed FROM the prediction, leaving a free descent
    direction in the prediction itself.  An external target has no such path.
    """

    def __init__(self, tol_mm=1.0, n_bins=48, min_px=15.0, min_blade_px=400.0, ref='fs',
                 shaft_frac=0.8, bin_spacing='dense_tip'):
        super().__init__()
        self.tol_mm = float(tol_mm)
        self.n_bins = int(n_bins)
        self.min_px = float(min_px)
        self.min_blade_px = float(min_blade_px)
        # ref='fs'   : the FS profile itself, shaft-centred, as a two-sided shape target
        #              (the reported model).  See the FS-REFERENCE note in the docstring.
        # ref='line' : fit a line to the shaft bins and require the tip not to fall BELOW
        #              its extrapolation (Table 2 "REL + line profile").
        # The original ref='cummax' barrier was removed on 2026-10-05; the BLINDNESS note
        # in the docstring says why it could not see the dominant deformation.
        assert ref in ('line', 'fs'), ref
        self.ref_mode = ref
        self.shaft_frac = float(shaft_frac)
        assert bin_spacing in ('uniform', 'dense_tip'), bin_spacing
        self.bin_spacing = bin_spacing

    def _edges(self, K, dev, dt):
        """Normalised bin edges on [0,1], s=0 at the SHAFT end and s=1 at the TIP.

        That orientation is not a guess: `_binned` orients the axis with `sgn` from the
        annotated tip pixel, and every downstream consumer already relies on it --
        `cummax` runs left to right over `[shaft ... tip]`, the `line` fit takes
        `shaft = [:, :ks]` and `tipw = [:, ks:]` with `ks = round(K * shaft_frac)`, and
        `ref='fs'` centres on the same `[:, :ks]` block.

        `dense_tip` puts MORE of the K bins near the tip:

            edge_i = 1 - (1 - i/K)**gamma,   gamma = 1.6

        The blade tapers toward the tip, so uniform arc-length bins hold progressively
        fewer pixels -- measured on ESD val at K=48, ~1939 px in the first bin against
        ~969 in the last -- and the last bin is the one `dip` reads.  A coarse last bin
        averages the tip together with the stretch just behind it, which is exactly the
        defect that quantile binning produced and that once reported "0.0 % violation,
        nothing to fix" on frames dipping by 6 mm.  gamma = 1.6 makes the last bin about
        a third of the length of the old uniform last bin while leaving the whole span
        [0,1] covered, so the barrier still sees the shaft.

        Bins with fewer than `min_px` pixels are dropped by `okb` rather than resized, so
        the extra tip resolution costs nothing where the mask is too thin to support it --
        which is why this is affordable at K=48.

        Both the prediction and the FS reference are cut at THESE edges (see `_binned`),
        so changing the spacing never breaks the per-bin comparison.
        """
        i = torch.arange(K + 1, device=dev, dtype=dt)
        e = i / K
        if self.bin_spacing == 'dense_tip':
            gamma = 1.6
            e = 1.0 - (1.0 - e).pow(gamma)
            e[0] = 0.0                        # exact endpoint, no pow() round-off
            e[-1] = 1.0
        return e

    def _binned(self, z, m, tip_uv, H, W, K, agg_w=None):
        """Bin one depth map along the blade's principal axis.

        Factored out so the prediction and the FS reference are binned by the SAME axis,
        the SAME span and the SAME bin edges.  All of those are derived from `m` (the
        knife mask) and the tip pixel, never from `z`, so they carry no gradient and are
        identical for both maps -- which is what makes a per-bin difference meaningful.

        `agg_w` overrides the per-pixel aggregation weight while leaving the axis and the
        bin edges derived from `m`.  ref='fs' needs exactly that: FS carries invalid
        instrument pixels (37.7 % of them on 731c1) whose unprojected z is 0, so the FS
        profile must be averaged over `m AND valid` while still being cut at the bin edges
        the full mask defines.  Returns (zb, cnt, okb, ok_f).
        """
        M = z.shape[0]
        dev, dt = z.device, z.dtype
        n = m.sum((1, 2))                                                  # [M]
        ok_f = (n >= self.min_blade_px).to(dt)

        vv, uu = torch.meshgrid(torch.arange(H, device=dev, dtype=dt),
                               torch.arange(W, device=dev, dtype=dt), indexing='ij')
        uu = uu.expand(M, H, W); vv = vv.expand(M, H, W)
        nz = n.clamp(min=1.0)
        cu = (uu * m).sum((1, 2)) / nz
        cv = (vv * m).sum((1, 2)) / nz
        du, dv = uu - cu[:, None, None], vv - cv[:, None, None]
        sxx = (du * du * m).sum((1, 2)) / nz
        syy = (dv * dv * m).sum((1, 2)) / nz
        sxy = (du * dv * m).sum((1, 2)) / nz
        th = 0.5 * torch.atan2(2 * sxy, (sxx - syy) + 1e-12)               # principal angle
        ax, ay = torch.cos(th), torch.sin(th)
        tu = tip_uv.reshape(M, 2).to(dt)
        sgn = torch.sign((tu[:, 0] - cu) * ax + (tu[:, 1] - cv) * ay)
        sgn = torch.where(sgn == 0, torch.ones_like(sgn), sgn)
        ax, ay = ax * sgn, ay * sgn                                        # oriented at the tip
        t = du * ax[:, None, None] + dv * ay[:, None, None]                # [M,H,W]

        BIG = 1e9
        tmin = torch.where(m > 0, t, torch.full_like(t, BIG)).amin((1, 2))
        tmax = torch.where(m > 0, t, torch.full_like(t, -BIG)).amax((1, 2))
        span = (tmax - tmin).clamp(min=1e-6)
        # Non-uniform edges are supported: `edges` is [K+1] on [0,1] and `b` is assigned by
        # bucketising the normalised coordinate against it.
        #
        # `right=True` -- and that is not cosmetic.  `floor(s*K)` sends a pixel sitting
        # exactly on an edge into the LOWER bin (floor(0.5*30) = floor(15.0) = 15 -> bin
        # 15, i.e. the bin that STARTS at 15).  `bucketize(..., right=False)` returns
        # `i` for `edges[i-1] <= v < edges[i]`, whose convention is one bin higher and
        # does NOT reduce to the old expression.  With `right=True` the returned index is
        # already `floor`'s answer, so bin `i` is `[edges[i-1], edges[i])` and at uniform
        # spacing the two agree bin-for-bin -- which is what keeps every historical number
        # bit-identical.  The `.clamp` keeps s == 1.0 (the extreme tip bin, where the
        # division rounds to exactly 1.0) out of the phantom bin K that a right-open
        # bucketize would otherwise return.
        s = (t - tmin[:, None, None]) / span[:, None, None]
        edges = self._edges(K, dev, dt)
        b = (torch.bucketize(s, edges, right=True) - 1).clamp(0, K - 1)
        bf = b.reshape(M, -1)
        mf = (m if agg_w is None else agg_w).reshape(M, -1)
        zf = z.reshape(M, -1)
        cnt = torch.zeros(M, K, device=dev, dtype=dt).scatter_add_(1, bf, mf)
        zs = torch.zeros(M, K, device=dev, dtype=dt).scatter_add_(1, bf, zf * mf)
        okb = (cnt >= self.min_px).to(dt)                                  # [M,K]
        zb = zs / cnt.clamp(min=1.0)
        return zb, cnt, okb, ok_f

    def forward(self, local_pts, knife_mask, tip_uv, norm_factor=None, gt_local_pts=None):
        """local_pts [B,N,H,W,3] (grad on), knife_mask [B,N,H,W], tip_uv [B,N,2].

        `gt_local_pts` (same shape, no grad) is REQUIRED by ref='fs' and ignored by the
        other two references.
        """
        B, N, H, W, _ = local_pts.shape
        M, K = B * N, self.n_bins
        P = local_pts.reshape(M, H, W, 3)
        m = knife_mask.reshape(M, H, W).to(P.dtype)
        z = P[..., 2]
        zero = 0.0 * P.mean()
        dev, dt = P.device, P.dtype
        if float((m.sum((1, 2)) >= self.min_blade_px).to(dt).sum()) == 0:
            return zero, zero, zero

        zb, cnt, okb, ok_f = self._binned(z, m, tip_uv, H, W, K)

        # Never detach a reference computed FROM the prediction.  The 2026-09-18 first
        # version did, so `relu(ref - zb - tol)` fell monotonically as the WHOLE blade
        # translated away from the camera: a free, never-exhausted descent direction, with
        # nothing opposing it under REL (`instr_weight=0.0` leaves the knife no depth
        # anchor).  The blade ran into the 1e4 clamp (p99 == max == 511298 mm) and
        # validation never noticed, because it only reaches C3VD (`instr_frac: 0.0000`).
        # The line fit stays in the graph (translation invariant); the FS reference is
        # external data, so detaching it is correct.
        two_sided = False
        zs_ = zb                      # the profile the violation is measured on; ref='fs'
                                      # swaps in a shaft-centred copy and leaves `zb`
                                      # itself alone, because `zbar` below is the runaway
                                      # guard and a centred profile has mean 0 by
                                      # construction -- it could not report a runaway.
        if self.ref_mode == 'fs':
            # The FS profile itself as a two-sided SHAPE target.  See the FS-REFERENCE
            # note in the class docstring for why this is not simply "supervise the blade
            # with FS depth" (that is what instr_weight=1 already does, and REL turns off
            # deliberately).
            if gt_local_pts is None:
                raise ValueError("blade_mono_ref='fs' needs gt_local_pts")
            zg = gt_local_pts.reshape(M, H, W, 3)[..., 2]
            # FS has invalid instrument pixels (z unprojects to 0).  Averaging those into
            # a bin would drag the reference toward the camera by an arbitrary amount, so
            # they are dropped from the AGGREGATION while the bin edges stay defined by
            # the full mask -- otherwise the two profiles would not be binned alike.
            gm = m * (zg > 0).to(dt)
            zg_b, _, okg, _ = self._binned(zg, m, tip_uv, H, W, K, agg_w=gm)
            both = okb * okg
            # Shaft-centred, both profiles: the claim is about SHAPE, not placement.  FS
            # and the model disagree on absolute scale by up to 4x (memory:
            # model-scale-not-trustworthy) and REL removes the blade's depth anchor
            # entirely, so an uncentred difference would be dominated by a translation
            # the model is not being asked to fix -- and, being a free never-exhausted
            # descent direction, is exactly the 2026-09-18 runaway.  Subtracting each
            # profile's own shaft mean makes the term invariant to both.
            ks = int(round(K * self.shaft_frac))
            sh = both.clone()
            sh[:, ks:] = 0.0
            sw = sh.sum(1).clamp(min=1e-6)
            zs_ = zb - ((zb * sh).sum(1) / sw)[:, None]
            zg_b = zg_b - ((zg_b * sh).sum(1) / sw)[:, None]
            # Detached: FS is data, not a quantity to be optimised.  This is NOT the
            # detached-reference bug -- that one detached a reference computed FROM the
            # prediction (cummax/line), leaving a downhill direction in the prediction
            # itself.  An external target has no such path.
            ref = zg_b.detach()
            scored = both * (sh.sum(1) >= 5).to(dt)[:, None]
            scored = scored.clone()
            scored[:, :ks] = 0.0                    # shaft defines the centring, is not scored
            two_sided = True
        else:
            # Least-squares line through the SHAFT bins, extrapolated over the tip.
            # Translation invariance holds for the same reason cummax does: the fit is a
            # linear functional of zb, so shifting the whole blade by c shifts `ref` by c
            # and leaves `ref - zb` unchanged.  Kept in the graph, never detached -- a
            # detached fit is the 2026-09-18 free-descent bug (see the note below).
            K_ = zb.shape[1]
            idx = torch.arange(K_, device=dev, dtype=dt)[None, :].expand_as(zb)
            ks = int(round(K_ * self.shaft_frac))
            shaft = okb.clone()
            shaft[:, ks:] = 0.0                                     # [M,K] weights
            sw = shaft.sum(1).clamp(min=1e-6)
            mx = (idx * shaft).sum(1) / sw
            my = (zb * shaft).sum(1) / sw
            dx = idx - mx[:, None]
            sxx_ = ((dx * dx) * shaft).sum(1)
            sxy_ = ((dx * (zb - my[:, None])) * shaft).sum(1)
            slope = sxy_ / sxx_.clamp(min=1e-6)
            ref = my[:, None] + slope[:, None] * dx
            # Only the TIP bins are scored; the shaft defines the reference and must not
            # be pulled toward its own fit (that would flatten a genuinely curved blade).
            # Frames whose shaft is too sparse to define a line are dropped entirely.
            tipw = okb.clone()
            tipw[:, :ks] = 0.0
            scored = tipw * (shaft.sum(1) >= 5).to(dt)[:, None]
        tol = (self.tol_mm / norm_factor.reshape(B, 1).expand(B, N).reshape(M).clamp(min=1e-6)
               if norm_factor is not None else
               torch.full((M,), self.tol_mm, device=dev, dtype=dt))
        # line is a one-sided barrier: only a tip BELOW the reference is a fault,
        # because "the blade rises faster than expected" is not the artefact.  The FS
        # reference is a target, so it is two-sided -- a tip riding ABOVE FS is the very
        # residual (+2.36 mm midΔ on W5) this reference exists to remove.
        d = ref - zs_
        viol = (torch.relu(d.abs() - tol[:, None]) if two_sided
                else torch.relu(d - tol[:, None])) * scored
        w = scored * ok_f[:, None]
        loss = weighted_mean(viol, w) + zero
        # Guard rail: the blade's own mean depth, so a runaway is visible in the log
        # instead of hiding behind an instrument-free validation set.  Deliberately over
        # ALL valid bins, not `w` -- in 'line' mode `w` covers only the tip, and a shaft
        # that ran away would then not show up here at all.
        zbar = weighted_mean(zb, okb * ok_f[:, None]) + zero
        return loss, (cnt * okb).sum(1).mean() + zero, zbar


# ---------------------------------------------------------------------------
# Final Loss
# ---------------------------------------------------------------------------
class Care3rLoss(nn.Module):
    def __init__(
        self,
        num_classes,
        train_conf=False,
        no_object_coefficient=0.1,
        metric_mode=False,
        aleatoric_conf=False,
        aleatoric_alpha=0.2,
        train_seg=None,
        seg_loss_weight=0.1,
        train_contact=False,
        contact_loss_weight=1.0,
        contact_hover_stab_delta=0.0,
        contact_hover_floor_mm=0.0,
        blade_mono_weight=0.0,
        blade_mono_tol_mm=1.0,
        # PROFILE reference: 'fs' (the reported model, the paired control and appendix A-D)
        # or 'line' (Table 2 "REL + line profile").  See BladeMonotonicLoss.
        blade_mono_ref='fs',
        blade_mono_shaft_frac=0.8,
        # Bin count and spacing along the blade.  Defaults are the 2026-09-21 revision:
        # 24 uniform bins -> 48 bins concentrated toward the tip.  See
        # BladeMonotonicLoss._edges for the measured reason (the blade tapers, so a
        # uniform last bin averages the tip with the stretch behind it -- the same defect
        # quantile binning produced and that `dip` reads out of the tip `tail`).
        blade_mono_bins=48,
        blade_mono_spacing='dense_tip',
        instr_weight=1.0,
        trim_quantile=1.0,
        trim_datasets=None,
        # Weight on the normal-smoothness term.  1.0 = the historical hardcoded value
        # = an exact no-op.  See PointLoss.__init__ for why this knob now exists.
        normal_weight=1.0,
        stereo_contact_mode='one_sided',
    ):
        super().__init__()
        self.train_conf = train_conf
        self.metric_mode = metric_mode
        self.aleatoric_conf = aleatoric_conf
        self.train_contact = train_contact
        self.contact_loss_weight = contact_loss_weight
        # train_seg decouples the segmentation loss from train_conf. Historically
        # seg was gated on `not train_conf` (3-stage: conf stage froze everything
        # and skipped seg). For end-to-end runs we want conf AND seg both on. When
        # train_seg is None we preserve the legacy behaviour (seg on iff not conf);
        # set it explicitly (True/False) to override.
        self.train_seg = (not train_conf) if train_seg is None else train_seg
        self.seg_loss_weight = seg_loss_weight
        self.point_loss = PointLoss(train_conf=train_conf, metric_mode=metric_mode,
                                    aleatoric_conf=aleatoric_conf, aleatoric_alpha=aleatoric_alpha,
                                    instr_weight=instr_weight,
                                    trim_quantile=trim_quantile, trim_datasets=trim_datasets,
                                    normal_weight=normal_weight)
        self.camera_loss = CameraLoss()
        self.seg_loss = MaskClassificationLoss(num_labels=num_classes, no_object_coefficient=no_object_coefficient)
        # Anti-kink prior on the knife.  0.0 == exact no-op (module not even built).
        self.blade_mono_weight = blade_mono_weight
        self.blade_mono_loss = (BladeMonotonicLoss(tol_mm=blade_mono_tol_mm,
                                                   n_bins=blade_mono_bins,
                                                   ref=blade_mono_ref,
                                                   shaft_frac=blade_mono_shaft_frac,
                                                   bin_spacing=blade_mono_spacing)
                                if blade_mono_weight > 0 else None)
        self.contact_loss = ContactPlaneLoss(
            hover_stab_delta=contact_hover_stab_delta,
            hover_floor_mm=contact_hover_floor_mm,
            stereo_contact_mode=stereo_contact_mode)

    def prepare_gt(self, gt):
        result_3d, result_seg = {}, {}
        dataset_names = gt[0]['dataset']

        idx_3d = [i for i, d in enumerate(dataset_names) if d in __3D_DATASETS__]
        idx_seg = [i for i, d in enumerate(dataset_names) if d in __SEG_DATASETS__]

        # Infer device from the first available tensor in the batch.
        device = gt[0]['img'].device

        result_3d['batch_idxs'] = torch.tensor(idx_3d, device=device)
        result_seg['batch_idxs'] = torch.tensor(idx_seg, device=device)

        result_3d['dataset_names'] = [dataset_names[i] for i in idx_3d]
        result_seg['dataset_names'] = [dataset_names[i] for i in idx_seg]
        # Per 3-D item: may its GT pose supervise CameraLoss (rule 1 of
        # datasets.__NO_CAMERA_LOSS_DATASETS__; rule 2 is applied once the poses are built).
        result_3d['pose_supervised'] = torch.tensor(
            [dataset_names[i] not in __NO_CAMERA_LOSS_DATASETS__ for i in idx_3d],
            dtype=torch.bool, device=device)

        # valid_masks: stacked over all frames → [B, N, H, W]
        valid_masks = torch.stack([view['valid_mask'] for view in gt], dim=1)
        # idx_3d/idx_seg are batch-item indices, so select along dim 0 (batch), not dim 1 (frame)
        result_3d['valid_masks'] = valid_masks[idx_3d] if idx_3d else valid_masks[:0]
        result_seg['valid_masks'] = valid_masks[idx_seg] if idx_seg else valid_masks[:0]

        # ── 3-D ground truth ────────────────────────────────────────────
        # pts3d / camera_pose are present only for 3-D datasets. After the
        # unified collate function they may be stored as a Python list
        # (mixed batch with seg items) or as a stacked tensor (pure 3-D
        # batch). Both cases are handled uniformly below.
        has_3d_key = len(idx_3d) > 0 and 'pts3d' in gt[0]
        if has_3d_key:
            masks = result_3d['valid_masks']   # [B_3d, N, H, W]

            pts3d_field = gt[0]['pts3d']
            if isinstance(pts3d_field, list):
                # Mixed batch: pts3d is a list of per-item arrays/None.  The
                # trainer moves every tensor in the collated batch to the GPU
                # before this function runs, so converting a tensor through
                # NumPy here fails when a batch mixes
                # item.  Stack tensors and arrays without crossing devices.
                def _stack_selected(field, indices, dtype=torch.float32):
                    if isinstance(field, torch.Tensor):
                        return field[indices].to(device=device, dtype=dtype)
                    values = []
                    for i in indices:
                        value = field[i]
                        if value is None:
                            raise ValueError(f"Missing {dtype} GT at batch index {i}")
                        values.append(value if isinstance(value, torch.Tensor)
                                      else torch.as_tensor(value))
                    return torch.stack(values, dim=0).to(device=device, dtype=dtype)

                gt_pts = torch.stack([
                    _stack_selected(view['pts3d'], idx_3d)
                    for view in gt
                ], dim=1)
                poses = torch.stack([
                    _stack_selected(view['camera_pose'], idx_3d)
                    for view in gt
                ], dim=1)
            else:
                # Homogeneous 3-D batch: pts3d is already a stacked tensor.
                gt_pts = torch.stack(
                    [view['pts3d'][idx_3d] for view in gt], dim=1
                ).float().to(device)
                poses = torch.stack(
                    [view['camera_pose'][idx_3d] for view in gt], dim=1
                ).float().to(device)

            B, N, H, W, _ = gt_pts.shape

            # Transform everything into first-frame camera coordinates.
            w2c_target = se3_inverse(poses[:, 0])
            gt_pts = torch.einsum(
                'bij, bnhwj -> bnhwi', w2c_target, homogenize_points(gt_pts)
            )[..., :3]
            poses = torch.einsum('bij, bnjk -> bnik', w2c_target, poses)
            # Rule 2: identity PSEUDO-poses (np.eye(4) on every frame -- Hamlyn, ESDContact,
            # KidneyDepthMetric, PolypVirtual) must not teach CameraLoss "the camera does not
            # move".  Exact test: real GT is never bit-identity on every frame of a clip.
            # __IMAGE_DATASETS__ (EndoSynth) is exempt -- one image replicated, identity is true.
            # N=1 items are caught too, harmlessly: CameraLoss is already zero for them.
            pseudo = (poses - torch.eye(4, device=device, dtype=poses.dtype)).abs().flatten(1).amax(1) < 1e-6
            exempt = torch.tensor([d in __IMAGE_DATASETS__ for d in result_3d['dataset_names']],
                                  dtype=torch.bool, device=device)
            result_3d['pose_supervised'] = result_3d['pose_supervised'] & ~(pseudo & ~exempt)

            # Normalise by mean scene depth so all scenes have similar scale.
            norm_factor = torch.ones(B, device=device)
            valid_batch = masks.sum([-1, -2, -3]) > 0
            if valid_batch.sum() > 0:
                B_ = int(valid_batch.sum())
                all_pts = gt_pts[valid_batch].clone()
                all_pts[~masks[valid_batch]] = 0
                all_dis = all_pts.reshape(B_, N, -1, 3).norm(dim=-1)
                norm_factor[valid_batch] = (
                    all_dis.sum(dim=[-1, -2])
                    / (masks[valid_batch].float().sum(dim=[-1, -2, -3]) + 1e-8)
                )
                gt_pts[valid_batch] /= norm_factor[valid_batch, None, None, None, None]
                poses[valid_batch, ..., :3, 3] /= norm_factor[valid_batch, None, None]

            extrinsics = se3_inverse(poses)
            gt_local_pts = torch.einsum(
                'bnij, bnhwj -> bnhwi', extrinsics, homogenize_points(gt_pts)
            )[..., :3]

            result_3d['global_points'] = gt_pts
            result_3d['camera_poses'] = poses
            result_3d['local_points'] = gt_local_pts
            result_3d['norm_factor'] = norm_factor

            # ── Contact-aware GT (ESDContact) ────────────────────────────
            # Gather the tip annotation, contact state and hover target for the
            # 3-D subset, aligned to idx_3d order (so ContactPlaneLoss reuses the same
            # batch_idxs / local_points / norm_factor). Non-contact 3-D datasets
            # contribute zeros/False so the per-sample masks gate them out.
            # tip/tissue pixel coords are in the (post-transform) frame grid; they
            # are stacked to [B_3d, N, ...]. d_side_mm is metric mm -> divide by the
            # per-scene norm_factor to live in the same unit space as local_points.
            def _gather_contact(key, default, dtype):
                default_t = torch.as_tensor(default, dtype=dtype)
                cols = []
                for view in gt:
                    raw = view.get(key)
                    per = []
                    for i in idx_3d:
                        val = None
                        if raw is not None:
                            try:
                                val = raw[i]
                            except (KeyError, TypeError, IndexError):
                                val = None
                        if val is None:
                            per.append(default_t)
                        elif torch.is_tensor(val):
                            per.append(val.detach().to(dtype).cpu())
                        else:
                            per.append(torch.as_tensor(np.asarray(val), dtype=dtype))
                    cols.append(torch.stack(per, dim=0))
                return torch.stack(cols, dim=1).to(device)   # [B_3d, N, ...]

            # Must match esd_stereo_dataset.K_TISSUE / precompute_contact_gt.K_TISSUE.
            # 16 -> 24 on 2026-08-26 (20260728/clip_2 labels up to P18).
            K_t = 24
            result_3d['tip_uv'] = _gather_contact('tip_uv', [-1.0, -1.0], torch.float32)
            result_3d['tip_valid'] = _gather_contact('tip_valid', False, torch.bool)
            result_3d['contact_state'] = _gather_contact('contact_state', 255, torch.long)
            result_3d['d_side_valid'] = _gather_contact('d_side_valid', [0] * K_t, torch.long)
            d_side_mm = _gather_contact('d_side_mm', [-1.0] * K_t, torch.float32)   # [B_3d, N, K]
            # to unit space: divide metric mm by per-scene norm_factor (only where valid)
            nf = norm_factor.clamp(min=1e-6).view(B, 1, 1)
            result_3d['d_side_unit'] = torch.where(d_side_mm >= 0, d_side_mm / nf, d_side_mm)
            result_3d['nearest_idx'] = _gather_contact('nearest_idx', -1, torch.long)
            # Instrument mask [B_3d, N, H, W] for ContactPlaneLoss's tissue-only ring.
            # Default must match the per-batch spatial size, so it can't use the fixed
            # default of _gather_contact; non-ESD samples contribute all-False (their
            # frames are gated out of the contact loss anyway).
            H_g, W_g = gt_pts.shape[2], gt_pts.shape[3]
            zeros_hw = torch.zeros((H_g, W_g), dtype=torch.bool)

            def _gather_hw_mask(key):
                """[B_3d, N, H, W] bool; frames from datasets without the key are all-False.

                Factored out when `knife_mask` joined `instr_mask` (2026-09-16) so the two
                cannot drift.  Note the key is ALWAYS written, even when no loader in the
                batch emits it -- DDP gathers per key and an absent key on one rank is the
                deadlock in fixed metric keys across ranks."""
                cols = []
                for view in gt:
                    raw = view.get(key)
                    per = []
                    for i in idx_3d:
                        val = None
                        if raw is not None:
                            try:
                                val = raw[i]
                            except (KeyError, TypeError, IndexError):
                                val = None
                        if val is None:
                            per.append(zeros_hw)
                        elif torch.is_tensor(val):
                            per.append(val.detach().to(torch.bool).cpu())
                        else:
                            per.append(torch.as_tensor(np.asarray(val), dtype=torch.bool))
                    cols.append(torch.stack(per, dim=0))
                return torch.stack(cols, dim=1).to(device)

            # Instrument mask for ContactPlaneLoss's tissue-only ring; knife mask for its
            # rigid-blade reparameterisation.  Defaults must match the per-batch spatial
            # size, so neither can use _gather_contact's fixed default.
            result_3d['instr_mask'] = _gather_hw_mask('instr_mask')
            result_3d['knife_mask'] = _gather_hw_mask('knife_mask')

        # ── Segmentation ground truth ────────────────────────────────────
        if idx_seg:
            result_seg['segmask'] = [
                torch.as_tensor(view['segmask'][i]).to(device)
                for view in gt for i in idx_seg
            ]
            result_seg['segclass'] = [
                torch.as_tensor(view['segclass'][i]).to(device)
                for view in gt for i in idx_seg
            ]
            # Collect ignore masks (H, W bool). Datasets that have no ignore
            # regions provide an all-False array; datasets
            # without the key get a zero-filled default.
            ignore_masks = []
            for view in gt:
                for i in idx_seg:
                    raw = view.get('ignore_mask')
                    if raw is not None:
                        mask = raw[i]
                        if not isinstance(mask, torch.Tensor):
                            mask = torch.as_tensor(np.asarray(mask))
                        ignore_masks.append(mask.bool().to(device))
                    else:
                        hw = view['segmask'][i].shape[-2:]
                        ignore_masks.append(torch.zeros(hw, dtype=torch.bool, device=device))
            result_seg['ignore_masks'] = ignore_masks

        result_3d['camera_intrinsics'] = (
            torch.stack([view['camera_intrinsics'][idx_3d] for view in gt], dim=1)
            if idx_3d else None
        )
        result_seg['camera_intrinsics'] = (
            torch.stack([view['camera_intrinsics'][idx_seg] for view in gt], dim=1)
            if idx_seg else None
        )

        return result_3d, result_seg, valid_masks

    def normalize_pred(self, pred, masks):
        local_points = pred['local_points']
        camera_poses = pred['camera_poses']
        B, N, H, W, _ = local_points.shape

        # normalize predict points
        all_pts = local_points.clone()
        all_pts[~masks] = 0
        all_pts = all_pts.reshape(B, N, -1, 3)
        all_dis = all_pts.norm(dim=-1)
        norm_factor = all_dis.sum(dim=[-1, -2]) / (masks.float().sum(dim=[-1, -2, -3]) + 1e-8)
        local_points  = local_points / norm_factor[..., None, None, None, None]

        if 'global_points' in pred and pred['global_points'] is not None:
            pred['global_points'] /= norm_factor[..., None, None, None, None]

        camera_poses_normalized = camera_poses.clone()
        camera_poses_normalized[..., :3, 3] /= norm_factor.view(B, 1, 1)

        pred['local_points'] = local_points
        pred['camera_poses'] = camera_poses_normalized
        pred['norm_factor'] = norm_factor

        return pred

    def forward(self, pred, gt_raw):
        final_loss = 0.0
        details = dict()
        gt_3d, gt_seg, valid_masks = self.prepare_gt(gt_raw)
        # Metric mode (VGGT-Omega style): GT is normalized to unit space in
        # prepare_gt, but predictions are left un-normalized so the model learns
        # to output absolute (unit-GT) geometry directly. In the default mode we
        # normalize predictions to their own unit space (scale-invariant).
        if not self.metric_mode:
            pred = self.normalize_pred(pred, valid_masks)

        # ── 3-D geometry losses ──────────────────────────────────────────
        point_loss, point_loss_details, scale = self.point_loss(pred, gt_3d)
        final_loss = final_loss + point_loss
        details.update(point_loss_details)

        camera_loss, camera_loss_details = self.camera_loss(pred, gt_3d, scale)
        final_loss = final_loss + camera_loss * 0.1
        details.update(camera_loss_details)

        # ── Segmentation loss (gated on train_seg; emits same keys every call so
        #    the empty-batch branch in MaskClassificationLoss stays DDP-symmetric) ──
        if self.train_seg:
            seg_loss, seg_loss_details = self.seg_loss(pred, gt_seg)
            final_loss = final_loss + seg_loss * self.seg_loss_weight
            details.update(seg_loss_details)

        # ── Contact-aware plane loss (gated on train_contact; ContactPlaneLoss emits
        #    the same keys every call so its empty branch stays DDP-symmetric) ──
        if self.train_contact:
            contact_loss, contact_loss_details = self.contact_loss(pred, gt_3d)
            final_loss = final_loss + contact_loss * self.contact_loss_weight
            details.update(contact_loss_details)

        if self.blade_mono_loss is not None:
            bids = gt_3d.get('batch_idxs') if isinstance(gt_3d, dict) else None
            kn = gt_3d.get('knife_mask') if isinstance(gt_3d, dict) else None
            tuv = gt_3d.get('tip_uv') if isinstance(gt_3d, dict) else None
            if bids is not None and len(bids) > 0 and kn is not None and tuv is not None:
                lp = torch.index_select(pred['local_points'], 0, bids)
                bm_loss, bm_px, bm_z = self.blade_mono_loss(
                    lp, kn, tuv, gt_3d.get('norm_factor'),
                    gt_local_pts=gt_3d.get('local_points'))
            else:
                bm_loss = 0.0 * pred['local_points'].mean()
                bm_px = bm_loss
                bm_z = bm_loss
            final_loss = final_loss + bm_loss * self.blade_mono_weight
            details['blade_mono_loss'] = bm_loss
            details['blade_mono_px'] = bm_px
            # Mean blade depth (unit space).  This is the key that would have caught the
            # detached-reference runaway on its first epoch; validation could not, because
            # it never sees an instrument pixel (`instr_frac: 0.0000`).
            details['blade_mono_z'] = bm_z

        return final_loss, details
