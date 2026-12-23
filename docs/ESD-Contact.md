# ESD-Contact

ESD-Contact contains 8,241 synchronized frames from 14 ex vivo endoscopic submucosal dissection clips recorded on porcine stomach specimens. Ten clips are available for training and four for validation. It includes primary endoscopic RGB, synchronized side views, annotated instrument masks and tip locations, verified interaction states, and stereo reference depth where available.

## Download and layout

The download link for `ESD-Contact.zip` will be added when the dataset is released. After extraction, use the `ESD-Contact/` directory as the dataset root.

| Path | Contents |
| --- | --- |
| `metadata.csv` | Clip-level split, camera configuration, and contact-supervision flags |
| `frames.csv` | Synchronized frame IDs, state, and annotation validity |
| `splits/train.txt` and `splits/validation.txt` | Clip IDs used in the paper |
| `clips/<clip_id>/left/` | Primary RGB for model inference |
| `clips/<clip_id>/annotations/contact_gt/` | Tip coordinates, state, and tissue landmarks |
| `clips/<clip_id>/annotations/class_labels/` | Instrument and ignore regions |
| `clips/<clip_id>/depth/` | FoundationStereo reference depth for the clips with paired endoscopic views |

The validation clips are `clip_001`, `clip_005`, `clip_011`, and `clip_012`. Use the recorded frame IDs and the order listed in the manifest. `clip_011` is the out-of-domain clip.

## Benchmark

A geometric model takes only the primary RGB and produces an aligned depth map per frame. The benchmark reads the median depth at the annotated tip and in an annulus around it, excluding instrument and ignore regions from the annulus. Tissue depth minus tip depth is the signed gap. A smaller gap gives a higher contact score. Depth in the in-domain clips is aligned to the tissue depth of the stereo reference. The out-of-domain clip uses the model's native scale.

A standalone CPU scoring command is planned. Its input will use the same per-frame depth format emitted by CARE3R, so external models can keep their own inference environments. See the [benchmark interface plan](benchmark-plan.md).
