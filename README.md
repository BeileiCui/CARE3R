<div align="center">
<h1 style="border-bottom: none; margin-bottom: 0px;">CARE3R: Contact-Aware Feed-Forward 3D Reconstruction for Surgical Endoscopy</h1>

**[Beilei Cui](https://beileicui.github.io/)**<sup>1</sup> &middot; **[Yiming Huang](https://lastbasket.github.io/)**<sup>1</sup> &middot; **[Zhiwei Fang](https://zhiwei-fang-00.github.io/)**<sup>1</sup> &middot; **[Zhiqing Tang](https://orcid.org/0009-0007-0779-5837)**<sup>1</sup> &middot; **[Mingwu Su](https://orcid.org/0009-0003-8891-6493)**<sup>1</sup> &middot; **[Guankun Wang](https://gkwang-cuhk.github.io/)**<sup>1</sup>
<br>
**[Changjing Liu](https://changjingliu.github.io/)**<sup>1</sup> &middot; **[Liangjing Shao](https://baymax-shao.netlify.app/)**<sup>1</sup> &middot; **[Long Bai](https://longbai-cuhk.github.io/)**<sup>1</sup> &middot; **[Huxin Gao](https://ghx-0228.github.io/)**<sup>1,&ast;</sup> &middot; **[Hongliang Ren](https://www.ee.cuhk.edu.hk/en-gb/people/academic-staff/professors/prof-ren-hongliang.asp)**<sup>1,2,&ast;</sup>

<sup>1</sup> The Chinese University of Hong Kong, Hong Kong SAR &emsp; <sup>2</sup> Shenzhen Loop Area Institute, China
<br>
<sup>&ast;</sup> Corresponding authors

**ICLR 2027**

<a href="https://arxiv.org/abs/2612.37408"><img src="https://img.shields.io/badge/arXiv-CARE3R-red" alt="arXiv"></a>
<a href="https://beileicui.github.io/CARE3R/"><img src="https://img.shields.io/badge/Project_Page-CARE3R-green" alt="Project Page"></a>
<a href="https://huggingface.co/BeileiCui/CARE3R"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Weights-blue" alt="Hugging Face Weights"></a>
<a href="https://huggingface.co/datasets/BeileiCui/ESD-Contact"><img src="https://img.shields.io/badge/Dataset-ESD--Contact-yellow" alt="ESD-Contact on Hugging Face"></a>

</div>

<p align="center">
  <img src="assets/care3r-overview.png" alt="Figure 1 from the CARE3R paper, showing instrument and tissue reconstructions, contact discrimination, and conventional geometry results" width="100%">
</p>

## 📰 News
- **2026-12-24** [arxiv](https://arxiv.org/abs/2612.37408) version is online.
- **2026-12-23** Released [ESD-Contact](https://huggingface.co/datasets/BeileiCui/ESD-Contact) with synchronized views, contact annotations and the training and validation splits used in the paper.
- **2026-12-23** Released the [CARE3R checkpoint](https://huggingface.co/BeileiCui/CARE3R) alongside the training and inference code. Explore the live demo on the [project page](https://beileicui.github.io/CARE3R/).

## 🔍 Overview

CARE3R reconstructs metric depth, point maps, camera poses, and instrument masks from monocular endoscopic RGB. Contact-aware supervision helps preserve the local geometry between the instrument and tissue during contact and hover.

## 🛠️ Installation

Use Python 3.10 or newer. Install a PyTorch and torchvision build that matches your CUDA setup, then install CARE3R and the pinned VGGT-Omega dependency.

```bash
git clone https://github.com/BeileiCui/CARE3R.git
cd CARE3R
pip install -e ".[model]"

git clone https://github.com/facebookresearch/vggt-omega.git /path/to/vggt-omega
git -C /path/to/vggt-omega checkout 39a0cb8af88554f15ddcb5354cd52bde588fa014
export VGGT_OMEGA_ROOT=/path/to/vggt-omega
```

The reference environment uses Python 3.11, PyTorch 2.5.1 with CUDA 12.4, and torchvision 0.20.1. See [training](docs/training.md) for the full training environment and recipes.

## 🚀 Basic usage

### Inference on an image sequence

Download the [CARE3R checkpoint](https://huggingface.co/BeileiCui/CARE3R/resolve/main/care3r.safetensors?download=true) and prepare a folder of numbered monocular RGB frames. Use a common image size and unique filename stems. The output directory should be new.

```bash
care3r-infer --checkpoint care3r.safetensors --images /path/to/frames --output outputs/example --save-geometry
```

The command saves camera-axis depth in millimetres to `depth/*.npy` and instrument masks to `masks/*.png`. With `--save-geometry`, it also writes camera-to-world poses, intrinsics, and point maps to `geometry/*.npz`. Each window has its own coordinate frame.

### Training and evaluation

See the [training recipe](docs/training.md) for data preparation, checkpoint initialization, and training stages. The [evaluation guide](docs/evaluation.md) covers depth, pose, reconstruction, and instrument segmentation.

## 💾 Checkpoints

| Checkpoint | Description | Download |
| --- | --- | --- |
| CARE3R | Final contact-aware reconstruction model | [Download safetensors](https://huggingface.co/BeileiCui/CARE3R/resolve/main/care3r.safetensors?download=true) · [Model card](https://huggingface.co/BeileiCui/CARE3R) |

See [third-party notices](NOTICE.md) for upstream terms.

## 📊 ESD-Contact benchmark

**[Dataset on Hugging Face](https://huggingface.co/datasets/BeileiCui/ESD-Contact)** · [Download ZIP (36.7 GB)](https://huggingface.co/datasets/BeileiCui/ESD-Contact/resolve/main/ESD-Contact.zip?download=true) · [Data format and splits](docs/ESD-Contact.md)

**ESD-Contact focuses on the relative geometry between the instrument tip and the surrounding tissue, a relationship that conventional dense reconstruction metrics can miss.**

ESD-Contact contains 8,241 synchronized frames across 14 ex vivo ESD clips. On the four validation clips, models receive only monocular endoscopic RGB. Synchronized side views help verify the contact and hover labels.

### How we measure contact

We use the same annotated tip and instrument mask for every model and measure two median depths on each predicted depth map.

- **Tip depth (orange)** comes from a 7 × 7 pixel window centered on the annotated tip.
- **Tissue depth (teal)** comes from a ring centered on the tip. Its inner and outer radii are 3% and 5% of the shorter image dimension. We exclude instrument and ignored pixels from the ring.

The **signed axial gap** is the median tissue depth minus the median tip depth. Smaller gaps suggest contact, so we rank frames by the negative gap for ROC AUC and AP.

<p align="center">
  <img src="assets/esd-contact-gap.png" width="900" alt="CARE3R predictions on two frames from Clip 001. The tip window and tissue ring give an axial gap of +11.51 mm during hover and +0.15 mm during contact. The synchronized side views show the annotated states.">
</p>

[Explore both examples and toggle the sampling regions](https://beileicui.github.io/CARE3R/#benchmark)

### Benchmark results

The three in-domain clips use per-frame tissue depth alignment to FoundationStereo. The out-of-domain clip keeps the model’s native scale. ROC AUC and AP are averaged across clips, balanced accuracy (bAcc) pools frames within each group, and Spearman ρ measures gap agreement with FoundationStereo in-domain. Higher is better for all reported metrics. See the [project page](https://beileicui.github.io/CARE3R/#benchmark-results) for the full results and CSV.

<table>
<thead>
<tr><th rowspan="2">Method</th><th colspan="3">All clips</th><th colspan="4">In-domain</th><th colspan="3">Out-of-domain</th></tr>
<tr><th>AUC</th><th>AP</th><th>bAcc</th><th>AUC</th><th>AP</th><th>bAcc</th><th>Spearman ρ</th><th>AUC</th><th>AP</th><th>bAcc</th></tr>
</thead>
<tbody>
<tr><td>Endo3R</td><td align="right">0.5499</td><td align="right">0.337</td><td align="right">0.532</td><td align="right">0.5455</td><td align="right">0.243</td><td align="right">0.500</td><td align="right">0.113</td><td align="right">0.5632</td><td align="right">0.620</td><td align="right">0.542</td></tr>
<tr><td>DUSt3R+GA</td><td align="right">0.5784</td><td align="right">0.385</td><td align="right">0.567</td><td align="right">0.5235</td><td align="right">0.258</td><td align="right">0.534</td><td align="right">0.118</td><td align="right">0.7430</td><td align="right">0.765</td><td align="right">0.694</td></tr>
<tr><td>Fast3R</td><td align="right">0.6993</td><td align="right">0.398</td><td align="right">0.536</td><td align="right">0.6754</td><td align="right">0.282</td><td align="right">0.609</td><td align="right">0.468</td><td align="right">0.7709</td><td align="right">0.746</td><td align="right">0.543</td></tr>
<tr><td>VGGT</td><td align="right">0.7712</td><td align="right">0.494</td><td align="right">0.572</td><td align="right">0.7830</td><td align="right">0.415</td><td align="right">0.717</td><td align="right">0.586</td><td align="right">0.7357</td><td align="right">0.732</td><td align="right">0.498</td></tr>
<tr><td>DAv3</td><td align="right">0.7974</td><td align="right">0.547</td><td align="right">0.674</td><td align="right">0.7766</td><td align="right">0.445</td><td align="right">0.704</td><td align="right">0.466</td><td align="right">0.8599</td><td align="right">0.854</td><td align="right">0.722</td></tr>
<tr><td>DAv3 (FT)</td><td align="right">0.8231</td><td align="right">0.565</td><td align="right">0.649</td><td align="right">0.8214</td><td align="right">0.465</td><td align="right">0.717</td><td align="right">0.631</td><td align="right">0.8282</td><td align="right">0.868</td><td align="right">0.652</td></tr>
<tr><td>VGGT-Ω</td><td align="right">0.8306</td><td align="right">0.590</td><td align="right">0.698</td><td align="right">0.8302</td><td align="right">0.511</td><td align="right">0.746</td><td align="right">0.637</td><td align="right">0.8316</td><td align="right">0.826</td><td align="right">0.709</td></tr>
<tr><td>Pi3</td><td align="right">0.8746</td><td align="right">0.665</td><td align="right">0.674</td><td align="right">0.8919</td><td align="right">0.624</td><td align="right"><strong>0.782</strong></td><td align="right">0.741</td><td align="right">0.8226</td><td align="right">0.788</td><td align="right">0.613</td></tr>
<tr><td><strong>CARE3R (Ours)</strong></td><td align="right"><strong>0.9489</strong></td><td align="right"><strong>0.881</strong></td><td align="right"><strong>0.777</strong></td><td align="right"><strong>0.9639</strong></td><td align="right"><strong>0.875</strong></td><td align="right">0.763</td><td align="right"><strong>0.859</strong></td><td align="right"><strong>0.9041</strong></td><td align="right"><strong>0.902</strong></td><td align="right"><strong>0.791</strong></td></tr>
</tbody>
</table>

A standalone scorer is planned. See the [scoring interface plan](docs/benchmark-plan.md).

## 📚 Documentation

- [ESD-Contact dataset format](docs/ESD-Contact.md)
- [Benchmark scoring interface](docs/benchmark-plan.md)
- [Training](docs/training.md)
- [Training data layout](docs/training-data.md)
- [Conventional evaluation](docs/evaluation.md)
- [Third-party notices](NOTICE.md)
- [Website source notes](docs/website-source.md)

## 📜 Citation

```bibtex
@inproceedings{cui2027care3r,
  title     = {CARE3R: Contact-Aware Feed-Forward 3D Reconstruction for Surgical Endoscopy},
  author    = {Cui, Beilei and Huang, Yiming and Fang, Zhiwei and Tang, Zhiqing and Su, Mingwu and Wang, Guankun and Liu, Changjing and Shao, Liangjing and Bai, Long and Gao, Huxin and Ren, Hongliang},
  booktitle = {International Conference on Learning Representations},
  year      = {2027},
  url       = {https://arxiv.org/abs/2612.37408}
}
```

## ⚖️ License

CARE3R-specific source and checkpoint licenses are pending. Third-party components remain subject to their own terms. Pi3 and VGGT-Omega include noncommercial research terms. See [NOTICE.md](NOTICE.md).
