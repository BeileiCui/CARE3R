import hydra
import os
import os.path as osp
import torch
import logging
import json
from omegaconf import DictConfig, ListConfig

from care3r.checkpoint import load_model
from evaluation.utils.interfaces import infer_videodepth
from evaluation.utils.files import get_all_sequences, list_imgs_a_sequence
from evaluation.utils.messages import set_default_arg
from evaluation.videodepth.utils import save_depth_maps


@hydra.main(version_base="1.2", config_path="../configs", config_name="eval")
def main(hydra_cfg: DictConfig):
    all_eval_datasets: ListConfig      = hydra_cfg.eval_datasets  # see configs/evaluation/videodepth.yaml
    all_data_info: DictConfig          = hydra_cfg.data           # see configs/data/depth.yaml
    pretrained_model_name_or_path: str = hydra_cfg.ours.pretrained_model_name_or_path  # see configs/evaluation/videodepth.yaml

    # 0. create model
    logger = logging.getLogger("videodepth-infer")
    model = load_model(pretrained_model_name_or_path, hydra_cfg.device,
                     scale_kv_dense=hydra_cfg.ours.get("scale_kv_dense", False))
    logger.info(f"Loaded CARE3R from {pretrained_model_name_or_path}")

    for idx_dataset, dataset_name in enumerate(all_eval_datasets, start=1):
        # 1. look up dataset config from configs/data
        if dataset_name not in all_data_info:
            raise ValueError(f"Unknown dataset in global data information: {dataset_name}")
        dataset_info = all_data_info[dataset_name]

        # 2. get the sequence list
        if dataset_info.type == "video":
            # most of the datasets have many sequences of video
            seq_list = get_all_sequences(dataset_info)
        elif dataset_info.type == "mono":
            raise ValueError("dataset type `mono` is not supported for videodepth evaluation")
        else:
            raise ValueError(f"Unknown dataset type: {dataset_info.type}")

        model = model.eval()
        output_root = osp.join(hydra_cfg.output_dir, dataset_name)
        logger.info(f"[{idx_dataset}/{len(all_eval_datasets)}] Infering videodepth on {dataset_name} dataset..., output to {osp.relpath(output_root, hydra_cfg.work_dir)}")

        # clip_len: process sequence in fixed-length clips to avoid OOM on long sequences
        clip_len = getattr(hydra_cfg, 'clip_len', None)

        # 3. infer for each sequence (video)
        for seq_idx, seq in enumerate(seq_list, start=1):
            filelist = list_imgs_a_sequence(dataset_info, seq)
            save_dir = osp.join(output_root, seq)

            if not hydra_cfg.overwrite and (osp.isdir(save_dir) and len(os.listdir(save_dir)) == 2 * len(filelist) + 1):
                logger.info(f"[{seq_idx}/{len(seq_list)}] Sequence {seq} already processed, skipping.")
                continue

            os.makedirs(save_dir, exist_ok=True)

            if clip_len is not None and clip_len < len(filelist):
                # process in non-overlapping clips, concatenate results
                clips = [filelist[i:i + clip_len] for i in range(0, len(filelist), clip_len)]
                all_depths, all_confs, total_time = [], [], 0.0
                for c_idx, clip in enumerate(clips, start=1):
                    t, d, conf = infer_videodepth(clip, model, hydra_cfg)
                    total_time += t if isinstance(t, float) else float(t)
                    all_depths.append(d.cpu())
                    if conf is not None:
                        all_confs.append(conf.cpu())
                    logger.info(f"[{seq_idx}/{len(seq_list)}] {seq} clip {c_idx}/{len(clips)} done (t={t:.2f}s)")
                depth_maps = torch.cat(all_depths, dim=0)
                conf_self  = torch.cat(all_confs, dim=0) if all_confs else None
                time_used  = total_time
            else:
                # time_used: float, or List[float] (len = 2)
                # depth_maps: (N, H, W), torch.Tensor
                # conf_self: (N, H, W) torch.Tensor, or just None is ok
                time_used, depth_maps, conf_self = infer_videodepth(filelist, model, hydra_cfg)

            logger.info(f"[{seq_idx}/{len(seq_list)}] Sequence {seq} processed, time: {time_used:.2f}s, saving depth maps...")
            save_depth_maps(depth_maps, save_dir, conf_self=conf_self)
            # save time
            with open(osp.join(save_dir, "_time.json"), "w") as f:
                json.dump({
                    "time": time_used,
                    "frames": len(filelist),
                    "clip_len": clip_len,
                }, f, indent=4)
    del model
    torch.cuda.empty_cache()


if __name__ == "__main__":
    set_default_arg("evaluation", "videodepth")
    os.environ["HYDRA_FULL_ERROR"] = '1'
    with torch.no_grad():
        main()
