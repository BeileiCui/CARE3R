# CARE3R

Contact-Aware Feed-Forward 3D Reconstruction for Surgical Endoscopy.

Project page: https://beileicui.github.io/CARE3R/

## Project page source

The GitHub Pages source is the static site in this repository:

- index.html is the page structure and scientific narrative.
- styles.css contains the responsive visual system.
- app.js provides the Gap Explorer, canvas pointmap preview, chart interaction, navigation, and citation copy button.
- demo-data.js contains downsampled signed-gap traces used by the first web preview.
- assets/ contains compressed web images and demo resources.

The interactive demo is a browser-side preview built from precomputed paper gap traces. It does not run CARE3R inference or expose model weights in the browser.

## Project status

CARE3R is an accepted ICLR 2027 paper. The repository is currently private. The released paper evaluates monocular RGB reconstruction of instrument–tissue geometry on the ESD-Contact validation clips.

## ESD-Contact dataset

ESD-Contact contains 8,241 synchronized frames from 14 ex vivo endoscopic submucosal dissection clips. It includes primary and side-view RGB, verified contact and hover labels, instrument masks, tip and tissue landmarks, and stereo reference depth where available. Three clips also include electrical resistance measurements.

The archive is named `ESD-Contact.zip`. The download link will be added here when the dataset release is ready. Until then, do not add an internal path or a private download URL.

After extraction, read `metadata.csv`, `frames.csv`, `splits/train.txt`, and `splits/validation.txt`. Public clip IDs use the normalized form `clip_001` through `clip_014`. The four validation clips are `clip_001`, `clip_005`, `clip_011`, and `clip_012`.

## Reproducing the paper

The released code and checkpoint instructions will be documented here after the public release is prepared. The paper's formal results currently remain in the private CARE3R work environment.

## Citation

Citation information will be added with the public release.
