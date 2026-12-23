# Training CARE3R

Source and configuration files are available in the [CARE3R repository](https://github.com/BeileiCui/CARE3R).

Use the same model package for training and inference. The launcher provides an H20 recipe and a smaller A6000 recipe. Both recipes use distributed training with Accelerate. Install the model dependencies and VGGT-Omega code as described in the [README](../README.md), then install training dependencies with `pip install -e ".[model,train]"`.

## Data

Configure the data roots via the following variables. An individual data path can also be overridden through Hydra.

```bash
export CARE3R_DATA_ROOT=/path/to/training-datasets
export ESD_CONTACT_ROOT=/path/to/ESD-Contact
export CARE3R_OUTPUT_ROOT=/path/to/training-outputs
care3r-prepare-esd --dataset "$ESD_CONTACT_ROOT"
```

`care3r-prepare-esd` writes perpendicular-distance targets under `training_targets/`. It reads the published layout and only prepares clips flagged for contact-aware training. The training loader uses the supplied archive's clip split and checks the presence of its required targets.

The base mixture uses C3VD, C3VDv2, SimCol, SCARED, StereoMIS, Hamlyn, PolypSense3D's virtual subset, EndoSynth, EndoVis18, KidneyDepth, and a separate in-house ESDSEG segmentation set. The adaptation and contact stages also use [ESD-Contact](https://huggingface.co/datasets/BeileiCui/ESD-Contact). See the [download instructions](ESD-Contact.md#download-and-layout). Obtain each public set from its provider and follow its access terms. ESDSEG is a separate input from ESD-Contact and has no public download link in this draft. See [data layout](training-data.md) for the expected prepared formats.

## Stages

Acquire `vggt_omega_1b_512.pt` from the [official VGGT-Omega model page](https://huggingface.co/facebook/VGGT-Omega). Use a separate output name for each run.

```bash
export VGGT_OMEGA_CHECKPOINT=/path/to/vggt_omega_1b_512.pt
CARE3R_HARDWARE=h20 bash scripts/train.sh geometry

export CARE3R_WARM_START=/path/to/geometry-run/checkpoints/checkpoint_39/pytorch_model.bin
CARE3R_HARDWARE=h20 bash scripts/train.sh adaptation

export CARE3R_WARM_START=/path/to/adaptation-run/checkpoints/checkpoint_19/pytorch_model.bin
CARE3R_HARDWARE=h20 bash scripts/train.sh contact
```

Use `no-contact` for the paired ablation retaining stereo-reference blade supervision, or `line-profile` for the line-reference variant. Use the same adaptation checkpoint for comparisons. `NUM_GPUS`, `CUDA_VISIBLE_DEVICES`, and Hydra overrides control local runs. Set `DRY_RUN=1` to print the resolved launch command without executing it.

The H20 presets follow the archived paper recipe. The geometry stage and final contact-stage settings include reconstructed launcher overrides because complete resolved configs for those runs were not archived. The released trained checkpoint is the reference for inference comparison. The A6000 preset has its own schedule and batch capacity.

## Export

```bash
python scripts/export_checkpoint.py /path/to/pytorch_model.bin /path/to/care3r.safetensors
```

The exporter keeps tensor values and dtypes, verifies the result against the source, and prints the SHA-256. Store the resulting weights outside Git.

## Checks

From the repository root, run the training-loss regression tests after installing the training dependencies. The fixtures are synthetic and do not launch training.

```bash
for test in tests/test_*.py; do
  python "$test" || exit
done
```
