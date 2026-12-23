<div align="center">

<h1>CARE3R: Contact-Aware Feed-Forward 3D Reconstruction for Surgical Endoscopy</h1>

<p>
  <a href="https://beileicui.github.io/CARE3R/"><img src="https://img.shields.io/badge/Project%20Page-CARE3R-0f766e?style=for-the-badge" alt="Project page"></a>
  <a href="https://github.com/BeileiCui/CARE3R"><img src="https://img.shields.io/badge/Code-GitHub-181717?style=for-the-badge&logo=github" alt="Code"></a>
  <a href="#esd-contact-benchmark"><img src="https://img.shields.io/badge/Benchmark-ESD--Contact-2563eb?style=for-the-badge" alt="ESD-Contact benchmark"></a>
  <a href="https://huggingface.co/BeileiCui/CARE3R"><img src="https://img.shields.io/badge/Weights-Hugging%20Face-ff9d00?style=for-the-badge&logo=huggingface" alt="Weights on Hugging Face"></a>
</p>

<p>
  <a href="https://beileicui.github.io/CARE3R/">Project page</a>
  &nbsp;&bull;&nbsp;
  <a href="https://github.com/BeileiCui/CARE3R">Code</a>
  &nbsp;&bull;&nbsp;
  <a href="#citation">Citation</a>
</p>

<p><strong>Beilei Cui</strong><sup>1</sup>, Yiming Huang<sup>1</sup>, Zhiwei Fang<sup>1</sup>, Zhiqing Tang<sup>1</sup>, Mingwu Su<sup>1</sup>, Huxin Gao<sup>1</sup>, Guankun Wang<sup>1</sup>, Changjing Liu<sup>1</sup>, Liangjing Shao<sup>1</sup>, Long Bai<sup>1</sup>, Hongliang Ren<sup>1,2</sup></p>

<p><sup>1</sup> The Chinese University of Hong Kong, Hong Kong SAR<br>
<sup>2</sup> Shenzhen Loop Area Institute, China</p>

<p><em>International Conference on Learning Representations (ICLR) 2027</em></p>

<img src="assets/radar.png" alt="CARE3R performance overview" width="760">

</div>

## 📰 News

- **2026-12-23** CARE3R training, inference, and conventional evaluation code is publicly available.
- **2026-12-23** The CARE3R project page is online with an interactive monocular reconstruction demo.
- **2026-12-23** ESD-Contact dataset release and standalone benchmark scorer are being prepared.

## 🔍 Overview

CARE3R reconstructs metric depth, point maps, camera poses, and instrument masks from monocular endoscopic RGB. Contact-aware supervision preserves the local geometry between the instrument and tissue during contact and hover.

## 🛠️ Installation

Use Python 3.10 or newer. Install a PyTorch and torchvision build that matches your CUDA setup, then install CARE3R and the pinned VGGT-Omega dependency.

~~~bash
git clone https://github.com/BeileiCui/CARE3R.git
cd CARE3R
pip install -e ".[model]"

git clone https://github.com/facebookresearch/vggt-omega.git /path/to/vggt-omega
git -C /path/to/vggt-omega checkout 39a0cb8af88554f15ddcb5354cd52bde588fa014
export VGGT_OMEGA_ROOT=/path/to/vggt-omega
~~~

The reference environment uses Python 3.11, PyTorch 2.5.1 with CUDA 12.4, and torchvision 0.20.1. See [training](docs/training.md) for the full training environment and recipes.

## 🚀 Basic usage

### Inference on an image sequence

Prepare a directory of monocular endoscopic RGB frames. Frames must share one image size and have unique filename stems.

~~~bash
care3r-infer   --checkpoint /path/to/care3r.safetensors   --images /path/to/monocular-frames   --output outputs/example   --save-geometry
~~~

The command writes one depth map in millimetres and one instrument mask for each frame. With --save-geometry, it also writes camera-to-world poses, intrinsics, and point maps for each non-overlapping inference window. Each window has its own coordinate frame.

### Training

Prepare the external datasets and set their roots as described in [training data](docs/training-data.md). Then launch one of the documented stages.

~~~bash
export CARE3R_DATA_ROOT=/path/to/training-datasets
export ESD_CONTACT_ROOT=/path/to/ESD-Contact
export CARE3R_OUTPUT_ROOT=/path/to/training-outputs

CARE3R_HARDWARE=h20 bash scripts/train.sh geometry
CARE3R_HARDWARE=h20 bash scripts/train.sh adaptation
CARE3R_HARDWARE=h20 bash scripts/train.sh contact
~~~

Use DRY_RUN=1 to print the resolved launch command. The training entry point never overwrites an existing checkpoint directory unless resume is explicitly enabled.

### Evaluation

Conventional geometry and segmentation evaluation commands are documented in [docs/evaluation.md](docs/evaluation.md). The ESD-Contact scorer is designed as a separate CPU-only tool so external models can keep their own inference environments. See the [benchmark interface](docs/benchmark-plan.md).

## 💾 Checkpoints

| Checkpoint | Description | Download |
| --- | --- | --- |
| CARE3R | Final contact-aware reconstruction model | [Hugging Face](https://huggingface.co/BeileiCui/CARE3R) |

The checkpoint is available from [Hugging Face](https://huggingface.co/BeileiCui/CARE3R). The SHA-256 checksum is 2a8b0efa6f1c8ef87c598b31b5843a26af2fd36b7d5794e2f95fba89881c7be5. See [third-party notices](NOTICE.md) for upstream terms. CARE3R source and checkpoint licensing details are still being finalized.

## 📊 ESD-Contact benchmark

ESD-Contact contains 8,241 synchronized frames across 14 ex vivo ESD clips. Four validation clips measure how well geometry distinguishes contact from hover. Models take only the primary RGB stream. Annotations and stereo reference depth are used for scoring.

The benchmark computes the signed gap between the annotated instrument tip and a tissue annulus around it. The table reports macro-averaged metrics over the four validation clips. In-domain clips use per-frame tissue-depth alignment, while the out-of-domain clip is evaluated in the model's native scale. Higher is better for every metric.

| Method | All AUC | All AP | All bAcc | In-domain AUC | In-domain AP | In-domain bAcc | Out-of-domain AUC | Out-of-domain AP | Out-of-domain bAcc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Endo3R | 0.5499 | 0.337 | 0.532 | 0.5455 | 0.243 | 0.500 | 0.5632 | 0.620 | 0.542 |
| DUSt3R+GA | 0.5784 | 0.385 | 0.567 | 0.5235 | 0.258 | 0.534 | 0.7430 | 0.765 | 0.694 |
| Fast3R | 0.6993 | 0.398 | 0.536 | 0.6754 | 0.282 | 0.609 | 0.7709 | 0.746 | 0.543 |
| VGGT | 0.7712 | 0.494 | 0.572 | 0.7830 | 0.415 | 0.717 | 0.7357 | 0.732 | 0.498 |
| DAv3 | 0.7974 | 0.547 | 0.674 | 0.7766 | 0.445 | 0.704 | 0.8599 | 0.854 | 0.722 |
| DAv3 (FT) | 0.8231 | 0.565 | 0.649 | 0.8214 | 0.465 | 0.717 | 0.8282 | 0.868 | 0.652 |
| VGGT-Ω | 0.8306 | 0.590 | 0.698 | 0.8302 | 0.511 | 0.746 | 0.8316 | 0.826 | 0.709 |
| Pi3 | 0.8746 | 0.665 | 0.674 | 0.8919 | 0.624 | 0.782 | 0.8226 | 0.788 | 0.613 |
| **CARE3R (Ours)** | **0.9489** | **0.881** | **0.777** | **0.9639** | **0.875** | **0.763** | **0.9041** | **0.902** | **0.791** |

The dataset archive and standalone scorer will be linked after their release is ready. See [dataset layout](docs/ESD-Contact.md) and the [scoring interface plan](docs/benchmark-plan.md).

## 📚 Documentation

- [ESD-Contact dataset format](docs/ESD-Contact.md)
- [Benchmark scoring interface](docs/benchmark-plan.md)
- [Training](docs/training.md)
- [Training data layout](docs/training-data.md)
- [Conventional evaluation](docs/evaluation.md)
- [Third-party notices](NOTICE.md)
- [Website source notes](docs/website-source.md)

## 📜 Citation

~~~bibtex
@inproceedings{cui2027care3r,
  title     = {CARE3R: Contact-Aware Feed-Forward 3D Reconstruction for Surgical Endoscopy},
  author    = {Cui, Beilei and Huang, Yiming and Fang, Zhiwei and Tang, Zhiqing and Su, Mingwu and Gao, Huxin and Wang, Guankun and Liu, Changjing and Shao, Liangjing and Bai, Long and Ren, Hongliang},
  booktitle = {International Conference on Learning Representations},
  year      = {2027}
}
~~~

## ⚖️ License

CARE3R-specific source and checkpoint licenses are pending. Third-party components remain subject to their own terms. Pi3 and VGGT-Omega include noncommercial research terms. See [NOTICE.md](NOTICE.md).