#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: bash scripts/train.sh <geometry|adaptation|contact|no-contact|line-profile> [Hydra overrides]

Set CARE3R_DATA_ROOT and NUM_GPUS. Set VGGT_OMEGA_CHECKPOINT for geometry
training, or CARE3R_WARM_START to the previous CARE3R checkpoint otherwise.
CARE3R_HARDWARE selects h20 (default) or a6000. Set DRY_RUN=1 to print the command.
EOF
}
if [[ $# -eq 0 || ${1:-} == --help ]]; then usage; exit 0; fi
stage=$1
shift
hardware=${CARE3R_HARDWARE:-h20}
case "$hardware" in
  h20) base_epochs=40; base_lr=5e-5; base_images=32; stage_epochs=20; iters=1000; stage_images=32; base_gpus=8; stage_gpus=4 ;;
  a6000) base_epochs=50; base_lr=9e-5; base_images=12; stage_epochs=10; iters=800; stage_images=12; base_gpus=4; stage_gpus=2 ;;
  *) echo "Unknown hardware preset: $hardware" >&2; exit 2 ;;
esac
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
if [[ "$stage" == geometry ]]; then
  ckpt=${VGGT_OMEGA_CHECKPOINT:-}
  gpu_count=${NUM_GPUS:-$base_gpus}
  args=(--config-name "base_$hardware" "name=care3r_geometry" "++model.freeze_backbone_blocks=12"
      "train.pixel_count_range=[100000,255000]" "train.image_num_range=[1,12]"
      "train.max_img_per_gpu=$base_images" "train.num_epoch=$base_epochs" "train.iters_per_epoch=1000"
      "train.lr_scheduler.max_lr=$base_lr" "log.ckpt_interval=10")
else
  ckpt=${CARE3R_WARM_START:-}
  gpu_count=${NUM_GPUS:-$stage_gpus}
  args=(--config-name "stage_$hardware" "name=care3r_${stage//-/_}"
      "train.num_epoch=$stage_epochs" "train.iters_per_epoch=$iters" "train.max_img_per_gpu=$stage_images")
  case "$stage" in
    adaptation) args+=("++loss.train_loss.train_contact=false") ;;
    contact|no-contact|line-profile)
      args+=("train.lr_scheduler.max_lr=1e-5" "train.optimizer.encoder_lr=1e-6"
          "++loss.train_loss.instr_weight=0.0" "++loss.train_loss.normal_weight=20.0"
          "++loss.train_loss.blade_mono_weight=0.3" "++loss.train_loss.blade_mono_tol_mm=0.2")
      case "$stage" in
        contact) args+=("++loss.train_loss.train_contact=true" "++loss.train_loss.blade_mono_ref=fs"
            "++loss.train_loss.contact_hover_floor_mm=1.04" "++loss.train_loss.contact_hover_stab_delta=0.05"
            "++loss.train_loss.contact_loss_weight=3.0") ;;
        no-contact) args+=("++loss.train_loss.train_contact=false" "++loss.train_loss.blade_mono_ref=fs") ;;
        line-profile) args+=("++loss.train_loss.train_contact=false" "++loss.train_loss.blade_mono_ref=line") ;;
      esac ;;
    *) echo "Unknown training stage: $stage" >&2; exit 2 ;;
  esac
fi
compute=()
if (( gpu_count > 1 )); then compute=(--multi_gpu); fi
cmd=(accelerate launch "${compute[@]}" --mixed_precision bf16 --num_machines 1 --num_processes "$gpu_count"
     --main_process_port "${MAIN_PORT:-29801}" -m care3r.training.cli "${args[@]}" "$@")
printf '%q ' "${cmd[@]}"
printf '\n'
if [[ "${DRY_RUN:-0}" == 1 ]]; then exit 0; fi
[[ -n "$ckpt" && -s "$ckpt" ]] || { echo "Set the initialization checkpoint to an existing file" >&2; exit 2; }
exec "${cmd[@]}"
