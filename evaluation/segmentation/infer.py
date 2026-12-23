import hydra
import os
import os.path as osp
import numpy as np
import cv2
import logging
import torch

from tqdm import tqdm
from omegaconf import DictConfig, ListConfig

from care3r.checkpoint import load_model
from evaluation.utils.interfaces import infer_monoseg, infer_videoseg
from evaluation.utils.files import list_imgs_a_sequence, get_all_sequences
from evaluation.utils.messages import set_default_arg
from evaluation.utils.segmentation import load_label_info, visualize_segmentation

@hydra.main(version_base="1.2", config_path="../configs", config_name="eval")
def main(hydra_cfg: DictConfig):
    all_eval_datasets: ListConfig      = hydra_cfg.eval_datasets  # see configs/evaluation/segmentation.yaml
    all_data_info: DictConfig          = hydra_cfg.data           # see configs/data/segmentation.yaml
    pretrained_model_name_or_path: str = hydra_cfg.ours.pretrained_model_name_or_path  # see configs/evaluation/segmentation.yaml


    # 0. create model
    model = load_model(pretrained_model_name_or_path, hydra_cfg.device,
                     scale_kv_dense=hydra_cfg.ours.get("scale_kv_dense", False))
    logger = logging.getLogger("segmentation-infer")
    logger.info(f"Loaded CARE3R from {pretrained_model_name_or_path}")

    for idx_dataset, dataset_name in enumerate(all_eval_datasets, start=1):
        # 1. look up dataset config from configs/data
        if dataset_name not in all_data_info:
            raise ValueError(f"Unknown dataset: {dataset_name}")
        dataset_info = all_data_info[dataset_name]

        # 2. get the sequence list
        if dataset_info.type == "video":
            # most of the datasets have many sequences of video
            seq_list = get_all_sequences(dataset_info)
        elif dataset_info.type == "mono":
            # some datasets (like nyu-v2) have only a set of images, only for monodepth
            seq_list = [None]
        else:
            raise ValueError(f"Unknown dataset type: {dataset_info.type}")

        # 2.1 get the label info for visualization
        label_info, id_to_color = load_label_info(dataset_info.label_info)
        logger.info("Successfully loaded label information:")
        for item in label_info:
            logger.info("{:<20} (ID: {}, Color: {})".format(item['name'], item['classid'], item['color']))

        # 3. infer for each sequence
        output_root = osp.join(hydra_cfg.output_dir, dataset_name)
        logger.info(f"[{idx_dataset}/{len(all_eval_datasets)}] Infering segmentation on {dataset_name} dataset..., output to {osp.relpath(output_root, hydra_cfg.work_dir)}")
        for seq_idx, seq in enumerate(seq_list):
            # 3.1 list the images in the sequence
            filelist = list_imgs_a_sequence(dataset_info, seq)
            save_dir = osp.join(output_root, seq) if seq is not None else output_root
            os.makedirs(save_dir, exist_ok=True)
            logger.info(f"[{seq_idx}/{len(seq_list)}] Processing {len(filelist)} images to {osp.relpath(save_dir, hydra_cfg.work_dir)}...")

            # 3.2 infer for each image
            N_CONTEXT = 8  # match training frame_num
            for file_idx, file in enumerate(tqdm(filelist)):
                # 3.2.1 skip if the file already exists
                stem = osp.splitext(file.split('/')[-1])[0]
                npy_save_path = osp.join(save_dir, stem + 'seg.npy')
                seg_save_path = osp.join(save_dir, stem + 'seg.png')
                if not hydra_cfg.overwrite and (osp.exists(npy_save_path) and osp.exists(seg_save_path)):
                    continue

                # 3.2.2 infer the seg map
                if dataset_info.type == "video":
                    # sliding window: up to N_CONTEXT frames ending at current frame
                    window_start = max(0, file_idx - N_CONTEXT + 1)
                    window_files = filelist[window_start : file_idx + 1]
                    seg_map = infer_videoseg(window_files, model, hydra_cfg)
                else:
                    seg_map = infer_monoseg(file, model, hydra_cfg)

                # 3.2.3 save the seg map to the save_dir as npy
                if isinstance(seg_map, torch.Tensor):
                    seg_map = seg_map.cpu().numpy()
                elif not isinstance(seg_map, np.ndarray):
                    raise ValueError(f"Unknown seg map type: {type(seg_map)}")
                np.save(npy_save_path, seg_map)

                # 3.2.4 also save the visualized png
                seg_map_color = visualize_segmentation(seg_map, id_to_color, file, 0.3)
                cv2.imwrite(seg_save_path, seg_map_color)

        # for each dataset
        logger.info(f"Segmentation inference for dataset {dataset_name} finished!")

    del model
    torch.cuda.empty_cache()
    logger.info(f"Segmentation inference for Pi3 finished!")

if __name__ == "__main__":
    set_default_arg("evaluation", "segmentation")
    os.environ["HYDRA_FULL_ERROR"] = '1'
    # os.environ["CUDA_LAUNCH_BLOCKING"] = '1'
    main()
