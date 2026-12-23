import math
import numpy as np

import torch
import torch.nn.functional as F
import torchvision.transforms as tvf
import time

from typing import List, Optional, Tuple
from omegaconf import DictConfig
from PIL import Image

from care3r.models.care3r_model import Care3rModel
from care3r.utils.geometry import se3_inverse
from scipy.spatial.distance import euclidean

PATCH = 16


def load_images(filelist: List[str], PIXEL_LIMIT: int = 255000, new_width: Optional[int] = None, verbose: bool = False, patch: int = PATCH):
    """
    Loads images from a directory or video, resizes them to a uniform size,
    then converts and stacks them into a single [N, 3, H, W] PyTorch tensor.
    """
    sources = []

    # --- 1. Load image paths or video frames ---
    for img_path in filelist:
        try:
            sources.append(Image.open(img_path).convert('RGB'))
        except Exception as e:
            print(f"Could not load image {img_path}: {e}")

    if not sources:
        print("No images found or loaded.")
        return torch.empty(0)

    if verbose:
        print(f"Found {len(sources)} images/frames. Processing...")

    # --- 2. Determine a uniform target size for all images based on the first image ---
    # This is necessary to ensure all tensors have the same dimensions for stacking.
    first_img = sources[0]
    W_orig, H_orig = first_img.size
    if new_width is None:
        scale = math.sqrt(PIXEL_LIMIT / (W_orig * H_orig)) if W_orig * H_orig > 0 else 1
        W_target, H_target = W_orig * scale, H_orig * scale
        k, m = round(W_target / patch), round(H_target / patch)
        while (k * patch) * (m * patch) > PIXEL_LIMIT:
            if k / m > W_target / H_target: k -= 1
            else: m -= 1
        TARGET_W, TARGET_H = max(1, k) * patch, max(1, m) * patch
    else:
        TARGET_W, TARGET_H = round(new_width / patch) * patch, round(H_orig * (new_width / W_orig) / patch) * patch
    if verbose:
        print(f"All images will be resized to a uniform size: ({TARGET_W}, {TARGET_H})")

    # --- 3. Resize images and convert them to tensors in the [0, 1] range ---
    tensor_list = []
    # Define a transform to convert a PIL Image to a CxHxW tensor and normalize to [0,1]
    to_tensor_transform = tvf.ToTensor()

    for img_pil in sources:
        try:
            # Resize to the uniform target size
            resized_img = img_pil.resize((TARGET_W, TARGET_H), Image.Resampling.LANCZOS)
            # Convert to tensor
            img_tensor = to_tensor_transform(resized_img)
            tensor_list.append(img_tensor)
        except Exception as e:
            print(f"Error processing an image: {e}")

    if not tensor_list:
        print("No images were successfully processed.")
        return torch.empty(0)

    # --- 4. Stack the list of tensors into a single [N, C, H, W] batch tensor ---
    return torch.stack(tensor_list, dim=0)


def load_and_resize(filelist: List[str], new_width: int, device: str, verbose: bool, patch: int = PATCH):
    """Resize primary RGB frames onto the model patch grid."""
    imgs = load_images(filelist, new_width=new_width, verbose=verbose, patch=patch).to(device)

    ori_h, ori_w = imgs.shape[-2:]
    patch_h, patch_w = ori_h // patch, ori_w // patch
    # (N, 3, h, w) -> (1, N, 3, h_p, w_p), both multiples of `patch`
    imgs = F.interpolate(imgs, (patch_h * patch, patch_w * patch), mode="bilinear", align_corners=False, antialias=True).unsqueeze(0)
    return imgs

def infer_monodepth(file: str, model: Care3rModel, hydra_cfg: DictConfig):

    imgs = load_and_resize([file], new_width=hydra_cfg.load_img_size, device=hydra_cfg.device, verbose=hydra_cfg.verbose)

    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    with torch.no_grad():
        with torch.amp.autocast(hydra_cfg.device, dtype=dtype):
            pred = model(imgs)

    points = pred['local_points'][0]         # (1, h_14, w_14, 3)

    if 'metric_scale' in pred and pred['metric_scale'] is not None:
        points = points * pred['metric_scale'][0].view(1, 1, 1, 1)

    depth_map = points[0, ..., -1].detach()  # (h_14, w_14)
    return depth_map  # torch.Tensor

def infer_videodepth(filelist: str, model: Care3rModel, hydra_cfg: DictConfig):

    imgs = load_and_resize(filelist, new_width=hydra_cfg.load_img_size, device=hydra_cfg.device, verbose=hydra_cfg.verbose)

    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16

    start = time.time()
    with torch.no_grad():
        with torch.amp.autocast(hydra_cfg.device, dtype=dtype):
            pred = model(imgs)
    end = time.time()

    depth_map = pred['local_points'][0, ..., -1]  # (N, h_14, w_14)
    if 'metric_scale' in pred and pred['metric_scale'] is not None:
        depth_map = depth_map * pred['metric_scale'][0, :, None, None]  # (N,) → (N,1,1)
    depth_conf = pred['conf'][0, ..., 0]          # (N, h_14, w_14)
    return end - start, depth_map, depth_conf

def infer_monoseg(file: str, model: Care3rModel, hydra_cfg: DictConfig):

    imgs = load_and_resize([file], new_width=hydra_cfg.load_img_size, device=hydra_cfg.device, verbose=hydra_cfg.verbose)

    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    with torch.no_grad():
        with torch.amp.autocast(hydra_cfg.device, dtype=dtype):
            pred = model(imgs)

    segs = pred['segs'][0] # (1, h_14, w_14, 1)
    segs_map = segs[0, ..., -1].detach()  # (h_14, w_14)

    return segs_map  # torch.Tensor


def infer_videoseg(filelist: List[str], model: Care3rModel, hydra_cfg: DictConfig):
    """Run segmentation on a window of N frames; returns the seg map for the last frame."""
    imgs = load_and_resize(filelist, new_width=hydra_cfg.load_img_size, device=hydra_cfg.device, verbose=hydra_cfg.verbose)

    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    with torch.no_grad():
        with torch.amp.autocast(hydra_cfg.device, dtype=dtype):
            pred = model(imgs)

    segs = pred['segs'][0]          # (N, h_14, w_14, 1)
    segs_map = segs[-1, ..., -1].detach()  # last frame → (h_14, w_14)

    return segs_map  # torch.Tensor

def infer_cameras_w2c(filelist: str, model: Care3rModel, hydra_cfg: DictConfig):

    imgs = load_and_resize(filelist, new_width=hydra_cfg.load_img_size, device=hydra_cfg.device, verbose=hydra_cfg.verbose)

    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16

    with torch.no_grad():
        with torch.amp.autocast(hydra_cfg.device, dtype=dtype):
            pred = model(imgs)

    poses_c2w_all = pred['camera_poses'].cpu()
    extrinsics = se3_inverse(poses_c2w_all[0])

    return extrinsics, None


def infer_cameras_c2w(filelist: str, model: Care3rModel, hydra_cfg: DictConfig):

    imgs = load_and_resize(filelist, new_width=hydra_cfg.load_img_size, device=hydra_cfg.device, verbose=hydra_cfg.verbose)

    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16

    with torch.no_grad():
        with torch.amp.autocast(hydra_cfg.device, dtype=dtype):
            pred = model(imgs)

    poses_c2w_all = pred['camera_poses'].cpu()

    return poses_c2w_all[0], None

def infer_mv_pointclouds(filelist: str, model: Care3rModel, hydra_cfg: DictConfig, data_size: Tuple[int, int]):

    imgs = load_and_resize(filelist, new_width=hydra_cfg.load_img_size, device=hydra_cfg.device, verbose=hydra_cfg.verbose)

    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16

    with torch.no_grad():
        with torch.amp.autocast(hydra_cfg.device, dtype=dtype):
            pred = model(imgs)

    global_points = pred['points'][0]  # (N, h, w, 3)
    global_points = F.interpolate(
        global_points.permute(0, 3, 1, 2), data_size,
        mode="bilinear", align_corners=False, antialias=True
    ).permute(0, 2, 3, 1)  # align to gt

    return global_points.cpu().numpy()

def infer_monosize(file: str, model: Care3rModel, tissue_ids: List, hydra_cfg: DictConfig):
    """
    Run monoseg + monodepth for lesion size estimation.

    Returns:
        img_rgb   : np.ndarray (H, W, 3) float32 in [0,1]
        local_pts : torch.Tensor (H, W, 3) — local (camera-frame) 3-D point map in mm
        masks_per_cls : dict[int -> np.ndarray bool (H, W)] — one binary mask per
                        tissue_id that has at least one predicted pixel; empty cls omitted.
    """
    imgs = load_and_resize([file], new_width=hydra_cfg.load_img_size, device=hydra_cfg.device, verbose=hydra_cfg.verbose)

    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    with torch.no_grad():
        with torch.amp.autocast(hydra_cfg.device, dtype=dtype):
            pred = model(imgs)

    # local_points: camera-frame 3-D coords — better for single-frame metric size
    local_pts = pred['local_points'][0]   # (1, H, W, 3)
    if 'metric_scale' in pred and pred['metric_scale'] is not None:
        local_pts = local_pts * pred['metric_scale'][0].view(1, 1, 1, 1)
    local_pts = local_pts[0].detach()     # (H, W, 3)

    segs_map = pred['segs'][0][0, ..., -1].detach()  # (H, W)

    masks_per_cls = {}
    for cls_id in tissue_ids:
        mask = (segs_map == cls_id).cpu().numpy()
        if mask.any():
            masks_per_cls[cls_id] = mask

    img_rgb = imgs.squeeze().permute(1, 2, 0).cpu().numpy()  # (H, W, 3) float32 [0,1]
    return img_rgb, local_pts, masks_per_cls
