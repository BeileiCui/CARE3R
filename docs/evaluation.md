# Evaluation

## ESD-Contact

See [dataset and benchmark](ESD-Contact.md) and the [independent scoring interface plan](benchmark-plan.md).

## Geometry and segmentation

Install the optional evaluation dependencies with `pip install -e ".[model,eval]"`. Configure the pretrained CARE3R checkpoint and prepared dataset directory.

```bash
export CARE3R_CHECKPOINT=/path/to/care3r.safetensors
export CARE3R_DATA_ROOT=/path/to/evaluation-datasets
python -m evaluation.monodepth.infer evaluation=monodepth name=care3r/monodepth
python -m evaluation.monodepth.eval evaluation=monodepth name=care3r/monodepth save_suffix=abs
python -m evaluation.monodepth.eval evaluation=monodepth_medscale name=care3r/monodepth save_suffix=medscale
```

| Task | Entry point(s) | Hydra selection |
| --- | --- | --- |
| Video depth | `evaluation.videodepth.infer`, `evaluation.videodepth.eval` | `videodepth` |
| Relative pose angles | `evaluation.relpose.eval_angle` | `relpose_angular` |
| Relative pose distances | `evaluation.relpose.eval_dist` | `relpose_distance` |
| Multiview reconstruction | `evaluation.mv_recon.eval` | `mv_recon` |
| Instrument segmentation | `evaluation.segmentation.infer`, `evaluation.segmentation.eval` | `segmentation` |
| SERV-CT depth | `evaluation.monodepth.infer`, `evaluation.monodepth.eval` | `zeroshot_servct_abs`, `zeroshot_servct_medscale`, `zeroshot_servct_rgbref` |
| Kvasir-Instrument segmentation | `evaluation.segmentation.infer`, `evaluation.segmentation.eval` | `zeroshot_kvasir_instrument` |

Use the same output name for inference and scoring. Results are written under `outputs/<name>/`. Dataset roots and evaluation settings are in `evaluation/configs/`. External baselines can keep their own environments and export depth to the ESD-Contact scorer.
