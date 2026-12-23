# Training data layout

The training configs expect the prepared directories below under `CARE3R_DATA_ROOT`. Use the dataset providers' release and access terms. Some loaders read prepared derivatives, such as aligned reference depth or downsampled images. Raw downloads need preparation before they match these layouts.

| Directory | Expected files |
| --- | --- |
| `C3VD` | Per-sequence `*_color.png`, `*_depth.tiff`, and `pose.txt` |
| `C3VDv2` | Per-sequence `rgb/`, `depth/`, and `pose.txt` |
| `SimCol` | Synthetic colon frames, depth, and saved positions and quaternions. Training and validation indices are under `misc/`. |
| `SCARED` | Per-keyframe `data/rgb_left_ds2/`, `depth_left_ds2/`, `depth_left_ds2_png/`, and `frame_data/`. Sequence lists are `train_file.txt` and `test_file.txt`. |
| `StereoMIS_processed` | Per-sequence `left/`, FoundationStereo `depth/`, `mask/` where available, and `pose.txt` |
| `hamlyn` | Per-sequence primary RGB, FoundationStereo `depth01_fs/`, and separate camera calibration |
| `PolypSense3D/Virtual-Dataset-For-PolypSense3D/Virtual Dataset For PolypSense3D/depth_estimation` | Virtual RGB and encoded depth, with `camera.txt` |
| `EndoSynth` | Prepared sample archives for RGB, depth, and instrumentation labels |
| `EndoVis18` | Per-split, per-sequence `left_frames/` and `class_labels/` |
| `KidneyDepthSubset` | Metric depth subset and SLAM sequences, including trajectories where available |
| `ESD_seg` | Separate in-house instrument segmentation set. Expected layout is `images/<sequence>/` and `class_labels/<sequence>/`. Override this root with `CARE3R_ESDSEG_ROOT`. |

Set `ESD_CONTACT_ROOT` to the extracted [ESD-Contact directory](ESD-Contact.md#download-and-layout) for the adaptation and contact-aware stages. The geometry stage does not use ESD-Contact. No dataset is installed with the code.

The repository includes the training loaders and ESD-Contact target generation. It does not include a consolidated raw-data preparation pipeline for the external datasets. Dataset-specific loading, decoding, and split rules are in `care3r/data/`. For exact reproduction, use the paper's prepared dataset versions. Using a reduced mixture is possible through Hydra overrides and changes the training recipe.
