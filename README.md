# CARE3R

**Contact-Aware Feed-Forward 3D Reconstruction for Surgical Endoscopy** | ICLR 2027

[Project page](https://beileicui.github.io/CARE3R/) | [Code repository](https://github.com/BeileiCui/CARE3R) | [ESD-Contact](docs/ESD-Contact.md) | [Training](docs/training.md) | [Evaluation](docs/evaluation.md) | [Website source](docs/website-source.md)

CARE3R reconstructs metric depth, point maps, camera poses, and instrument masks from monocular endoscopic RGB. Contact-aware supervision helps preserve the local geometry between the instrument and tissue during contact and hover.

## Quick start

Use Python 3.10 or newer. Install a PyTorch and torchvision build that matches your CUDA setup. Then install CARE3R and the pinned VGGT-Omega dependency.

~~~bash
git clone https://github.com/BeileiCui/CARE3R.git
cd CARE3R
pip install -e ".[model]"

git clone https://github.com/facebookresearch/vggt-omega.git /path/to/vggt-omega
git -C /path/to/vggt-omega checkout 39a0cb8af88554f15ddcb5354cd52bde588fa014
export VGGT_OMEGA_ROOT=/path/to/vggt-omega
~~~

The reference environment uses Python 3.11, PyTorch 2.5.1 with CUDA 12.4, and torchvision 0.20.1. See [training](docs/training.md) for environment setup, data, and training stages.

~~~bash
care3r-infer --checkpoint /path/to/care3r.safetensors --images /path/to/monocular-frames --output outputs/example --save-geometry
~~~

The command saves per-frame depth in millimetres and an instrument mask. With geometry export enabled, it also saves camera-to-world poses, intrinsics, and point maps per inference window. Each window has its own coordinate frame.

## Checkpoints

| Checkpoint | Description | Download |
| --- | --- | --- |
| CARE3R | Final contact-aware reconstruction model | Pending |
| CARE3R without contact supervision | Paired ablation from the paper | Pending |

Checkpoint links will be added after model distribution is ready. See [third-party notices](NOTICE.md) for terms applying to the source and upstream models.

## ESD-Contact benchmark

ESD-Contact contains 8,241 synchronized frames across 14 ex vivo ESD clips. Four validation clips measure how well geometry distinguishes contact from hover. Models take only the primary RGB stream. Annotations and stereo reference depth are used for scoring.

The dataset archive and standalone scorer will be linked after their release is ready. See [dataset layout and benchmark protocol](docs/ESD-Contact.md) and the [scoring interface plan](docs/benchmark-plan.md).

## Citation

~~~bibtex
@inproceedings{cui2027care3r,
  title     = {CARE3R: Contact-Aware Feed-Forward 3D Reconstruction for Surgical Endoscopy},
  author    = {Cui, Beilei and Huang, Yiming and Fang, Zhiwei and Tang, Zhiqing and Su, Mingwu and Gao, Huxin and Wang, Guankun and Liu, Changjing and Shao, Liangjing and Bai, Long and Ren, Hongliang},
  booktitle = {International Conference on Learning Representations},
  year      = {2027}
}
~~~
## License

CARE3R-specific source and checkpoint licenses are pending. Third-party components remain subject to their own terms. Pi3 and VGGT-Omega include noncommercial research terms. See [NOTICE.md](NOTICE.md).
