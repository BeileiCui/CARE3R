# ESD-Contact scoring interface

## User workflow

The evaluator consumes predicted depth and the ESD-Contact release archive. Use a separate optional dependency group, `benchmark`, with NumPy, Pillow, SciPy and scikit-learn. The scoring command will run on CPU with no model weights, PyTorch or VGGT-Omega.

1. Extract the archive. Use the four IDs in `splits/validation.txt` and the associated primary RGB frames.
2. Run a geometry model on each primary stream. Save one positive, camera-axis depth map per scored frame as `predictions/<clip_id>/depth/<frame_id>.npy`.
3. Score that directory on CPU. The script writes a summary and a per-frame audit.

Proposed commands for the public evaluator:

```bash
pip install ".[benchmark]"
care3r-eval-esd --dataset /data/ESD-Contact \
  --predictions outputs/my-model --output outputs/my-model-esd
```

CARE3R's inference CLI already emits the per-frame files in the expected layout when its output is set to `outputs/my-model/<clip_id>` for each clip. The same command can score any model whose output can be expressed as registered camera-axis depth.

## Prediction contract

- Each scored frame has a numeric `(height, width)` map on the stored primary RGB grid. Use float32 in millimetres for metric methods. Metric depth exported in metres can be converted with an explicit units option. Files are loaded with `allow_pickle=False`.
- Unprojected camera-space point maps can export their Z channel. A world-space point cloud first requires projection using the model's camera pose and intrinsics. Inverse depth and disparity require a model-specific conversion before export.
- Models that resize or crop must map predictions back to the primary image grid. The CARE3R exporter already applies the paper's bilinear resize. A third-party adapter example will include the same resize with half-pixel sampling. The scorer will reject shape mismatch to avoid silently stretching cropped predictions.
- For relative-depth models, supply native positive camera-axis depth in the units used by the model or the paper's published adapter. AUC and AP on the out-of-domain clip represent ranking in that representation. No out-of-domain result is reported as a metric clearance. An affine shift is not equivalent to multiplicative scale alignment. Document conversions and native units in optional prediction metadata because validity selection can depend on the range.
- Data labels are for scoring. The model never sees the side view, the synchronized second endoscopic view, annotation, or reference depth as inputs. Use the ordered primary stream. Keep the benchmark's 8-frame contiguous windows as the paper-comparable setting for multi-frame models. The final partial window is retained. Use the order in `frames.csv` for inference windows, including frames that will be excluded from scoring. Validate that CARE3R filename order matches the manifest before using its folder inference command. Check the manifest against the archived Table 1 windows.
- Fail with a clear error for missing required frames, invalid shape, or unsupported encoding. Record invalid geometry separately from missing predictions, with per-clip frame and class coverage. Partial comparisons should be explicitly marked and kept separate from paper-comparable results.

## Match the final manuscript protocol

1. Read the official split, annotation masks, tip validity, and state. Contact and hover are scored for classification. Near contributes only to the reference-gap correlation when valid. Unknown states are excluded.
2. For the three in-domain clips, scale the prediction per frame by the ratio of stereo-reference to predicted median tissue depth on their shared valid tissue pixels. Exclude instrument IDs 1 and 2 and ignore ID 10 from this scale fit. Decode the original 16-bit FoundationStereo PNGs in millimetres using the archived conversion. Use the native scale in `clip_011`.
3. Use a 7×7 neighbourhood centered on the rounded tip. Prefer the annotated instrument pixels when at least three are valid. Otherwise use the valid neighbourhood pixels. Take the median of valid tissue depths in the annulus from 3% to 5% of the image's short side, with instrument and ignore pixels removed. Keep the signed tissue-minus-tip result. Port the archived rules for valid depth, minimum support and missing readouts verbatim and document them alongside the scorer.
4. Report macro per-clip ROC AUC and average precision using the negated signed gap. Reproduce the paper's pooled balanced accuracy with absolute gaps for the in-domain group and gap divided by tissue depth for the mixed and out-of-domain groups. Compute Spearman correlation within each in-domain clip on valid prediction/reference pairs and take the mean across clips. Report all clips, in-domain, out-of-domain, and per-clip metrics. The reference depth serves scale and correlation. The verified image and sensor annotations provide the contact labels.
5. Write `summary.json`, `per_clip.csv`, and `per_frame.csv`. Include protocol version, coverage, invalidity reasons, fitted scale, tip and ring medians, signed gaps, and reference gap where available. Tag outputs that use a different prediction protocol or frame cohort.

## Acceptance checks for implementation

- The current archive manifest has been compared with the archived Table 1 inference windows. The four sequences have identical membership and order.
- Rebuild the exact 2,809 binary-scored frames from the released manifest and verify 845 contact and 1,964 hover. Verify that 21 near and 26 unknown frames account for the remainder of the 2,856 validation frames. Near can contribute to in-domain Spearman correlation. Unknown is excluded from scoring.
- Compare regenerated per-frame gaps with the archived protocol for CARE3R, Pi3, and at least one other baseline. Check both camera domains. Compare Table 1 rounded values and full-precision summary within the numeric tolerance justified by resize and parameter choices.
- Include synthetic tests for the gap sign, tip-mask fallback, the valid ring, image boundaries, units, missing frames, uneven clip sizes, and constant model predictions. Include an example generated entirely from synthetic arrays.
- Freeze the scoring protocol before release. Keep dataset access, model weights, and evaluator install independent.
