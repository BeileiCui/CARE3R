"""Infer depth, point maps, camera poses and instrument masks from monocular RGB."""

import argparse
from contextlib import nullcontext
from pathlib import Path

import numpy as np
from PIL import Image


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff"}


def load_frames(paths, width=512, patch=16, device="cuda"):
    import torch
    from torchvision.transforms.functional import to_tensor

    images = []
    size = None
    for path in paths:
        with Image.open(path) as img:
            if size is None:
                size = img.size
                w, h = size
                tw = max(1, round(width / patch)) * patch
                th = max(1, round(h * width / w / patch)) * patch
            if img.size != size:
                raise ValueError("Use a sequence with a common image size")
            images.append(to_tensor(img.convert("RGB").resize((tw, th), Image.Resampling.LANCZOS)))
    if not images:
        raise ValueError("At least one image is required")
    return torch.stack(images).unsqueeze(0).to(device), size


def predict(model, paths, width=512, device="cuda"):
    import torch

    imgs, size = load_frames(paths, width=width, patch=model.patch_size, device=device)
    device = torch.device(device)
    autocast = nullcontext()
    if device.type == "cuda":
        dtype = torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
        autocast = torch.autocast("cuda", dtype=dtype)
    with torch.inference_mode(), autocast:
        raw = model(imgs)
        points = raw["points"][0].float()
        local = raw["local_points"][0].float()
        poses = raw["camera_poses"][0].float().clone()
        if raw["metric_scale"] is not None:
            scale = raw["metric_scale"][0].float().reshape(())
            points = points * scale
            local = local * scale
            poses[..., :3, 3] *= scale
    return {
        "depth_mm": local[..., 2],
        "local_points_mm": local,
        "points_mm": points,
        "camera_to_world_mm": poses,
        "intrinsics": raw["intrinsics"][0].float(),
        "instrument_mask": raw["segs"][0, ..., 0],
    }, size


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True, help="Directory of primary RGB frames, ordered by filename")
    parser.add_argument("--output", type=Path, required=True, help="New directory for the exported predictions")
    parser.add_argument("--window", type=int, default=8, help="Frames per nonoverlapping window")
    parser.add_argument("--width", type=int, default=512, help="Model input width before patch rounding")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--save-geometry", action="store_true", help="Save point maps, poses, and intrinsics at the processed image resolution")
    args = parser.parse_args(argv)
    if args.width < 16 or args.window < 1:
        parser.error("--width must be at least 16 and --window must be positive")
    if not args.checkpoint.is_file() or not args.images.is_dir():
        parser.error("Provide an existing checkpoint and image directory")
    frames = sorted(p for p in args.images.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
    if not frames or len({p.stem for p in frames}) != len(frames):
        parser.error("The image directory must contain images with unique filename stems")
    if args.output.exists():
        parser.error("Choose a new output directory")

    import torch.nn.functional as F
    from .checkpoint import load_model

    model = load_model(args.checkpoint, device=args.device)
    depth_dir = args.output / "depth"
    mask_dir = args.output / "masks"
    depth_dir.mkdir(parents=True)
    mask_dir.mkdir()
    if args.save_geometry:
        (args.output / "geometry").mkdir()
    for start in range(0, len(frames), args.window):
        batch = frames[start:start + args.window]
        result, (w, h) = predict(model, batch, width=args.width, device=args.device)
        depths = F.interpolate(result["depth_mm"][:, None], (h, w), mode="bilinear", align_corners=False)[:, 0].cpu().numpy()
        masks = F.interpolate(result["instrument_mask"][:, None].float(), (h, w), mode="nearest")[:, 0].byte().cpu().numpy()
        for frame, depth, mask in zip(batch, depths, masks):
            np.save(depth_dir / (frame.stem + ".npy"), depth, allow_pickle=False)
            Image.fromarray(mask).save(mask_dir / (frame.stem + ".png"))
        if args.save_geometry:
            info = {key: val.cpu().numpy() for key, val in result.items()
                    if key not in {"depth_mm", "instrument_mask"}}
            np.savez_compressed(args.output / "geometry" / f"{start:06}.npz",
                                frames=[p.stem for p in batch], **info)
    print(f"Saved {len(frames)} predictions to {args.output}")


if __name__ == "__main__":
    main()
