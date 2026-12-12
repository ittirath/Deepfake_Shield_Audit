# Deepfake Shield Audit
Is social-media compression a vulnerability factor for anti-deepfake shields?
We audit DF-RAP against SimSwap under compression, and train a U-Net to strip the shield.
Project context, methods and decisions: [PROJECT.md](PROJECT.md). Short proposal for the supervisor: [docs/proposal/proposal.pdf](docs/proposal/proposal.pdf) (source: `proposal.html`).

## Pipeline
CelebA-HQ (256) -> DF-RAP (shield) -> JPEG compression -> U-Net (purify) -> SimSwap -> FaceNet / AdaFace / ArcFace (score)

## Setup

Requirements: Linux (or WSL2), ~15 GB of disk, an **NVIDIA GPU** recommended (~3 GB VRAM).
Everything also runs on CPU through `src/dfrap_api.py`, which is fine for small tests but too slow for the experiments.

Target layout. Only our own code and results are tracked; everything else is git-ignored:

```
deepfake-shield-audit/
├── PROJECT.md  README.md  requirements.txt
├── docs/proposal/  proposal.html (source) · proposal.pdf
├── scripts/  setup_dfrap.sh · prepare_celebahq.py · annotate_demographics.py · smoke_test.py
├── src/      dfrap_api.py   ← the only module that imports DF_RAP
│             compression.py (JPEG) · metrics.py (FaceNet / AdaFace / ArcFace) · shields.py (PGD-EOT)
│             demographics.py (final ethnicity per person) · pairs.py (splits, matched pairs) · calibration.py (τ)
│             rq1.py (resumable shield / swap loops) · configs.py (write-once configs)
├── notebooks/ 01_baseline_visual.ipynb · 02_demographic_labels.ipynb (FairFace conflicts → final ethnicity)
│             03_RQ1.ipynb (RQ1 full run)
├── configs/                 ← splits.csv · pairs.csv · tau.json · rq1.json, written once by notebook 03 (committed)
├── results/                 ← result CSVs, e.g. rq1/swap_scores.csv (committed)
├── external/                ← ignored: upstream repos at pinned commits, set up by scripts/setup_dfrap.sh, never edited
│   ├── AdaFace/             judge (only net.py is used) + pretrained/adaface_ir101_webface12m.ckpt
│   └── DF_RAP/              the audited shield
│       ├── checkpoints/ComGAN/ComG_model.pt
│       ├── SimSwap/arcface_model/arcface_checkpoint.tar
│       └── SimSwap/checkpoints/people/latest_net_G.pth   (+ the other files of that folder)
└── data/                    ← ignored, except data/celebahq_256/_demographics.csv
    ├── CelebAMask-HQ/       CelebA-HQ-img/ (30k × 1024²) + CelebA-HQ-to-CelebA-mapping.txt
    ├── celeba/Anno/         identity_CelebA.txt · list_attr_celeba.txt
    ├── celebahq_256/        our 256×256 PNGs + _index.csv (made by prepare_celebahq.py)
    │                        + _demographics.csv (FairFace ethnicity + CelebA gender/age, committed)
    └── rq1/                 shields as PNG + calibration embedding cache (made by notebook 03)
```

### 1. Environment

```bash
conda create -n dfrap python=3.8 -y
conda activate dfrap
pip install -r requirements.txt                       # pulls the +cu113 torch wheels from the PyTorch index
python -m ipykernel install --user --name dfrap       # makes the env selectable as a Jupyter kernel
pip freeze > results/env_used.txt                     # record exact versions (Pillow's JPEG encoder matters)
```

Do not install unpinned packages into this env (`pip install facenet-pytorch` without a version, for example):
recent versions upgrade torch/numpy and break DF_RAP.

### 2. Clone the upstream code: DF_RAP and AdaFace

```bash
bash scripts/setup_dfrap.sh
```

The first run clones two repositories at pinned commits into `external/` (git-ignored; used as released, never edited):

| Repository | Role in the project | Folder |
|---|---|---|
| [DF_RAP](https://github.com/ZOMIN28/DF_RAP) | The audited shield; also ships SimSwap, ComGAN and DiffJPEG | `external/DF_RAP/` |
| [AdaFace](https://github.com/mk-minchul/AdaFace) | Second independent face recogniser (judge); we only use its `net.py` | `external/AdaFace/` |

It then stops with `✘ missing ...`. That is expected: the weights of step 3 go *inside* these two folders, so they have
to exist first. Don't create them by hand before this run (the clone would then fail; the script tells you if so).
(Older checkouts had `DF_RAP/` at the project root: the script moves it into `external/` with its weights and data.)

### 3. Download the weights (manual, Google Drive)

**DF-RAP** (shield, SimSwap, SimSwap's ArcFace = the optimistic judge, ComGAN):

| What | Link | Put it at |
|---|---|---|
| ComGAN & PertG | [Drive file](https://drive.google.com/file/d/18opqlLzn5MCTboKkwcq58sSdkxKE3WOU/view?usp=drive_link) | `external/DF_RAP/checkpoints/checkpoints.zip` |
| ArcFace | [SimSwap (old) Drive folder](https://drive.google.com/drive/folders/1tGqLa87UogpMoDbzthsclIcL52-jHbk_?usp=drive_link) | `external/DF_RAP/SimSwap/arcface_model/arcface_checkpoint.tar`. **Do not extract**: despite the `.tar`, it is a PyTorch file |
| SimSwap generator | same Drive folder | `external/DF_RAP/SimSwap/checkpoints/people/` (folder with `latest_net_G.pth`, `latest_net_D1/D2.pth`, `opt.txt`, …) |

- Leave the zips as they are: `setup_dfrap.sh` extracts them to the right place.
- Use the **Google Drive "old" SimSwap weights**, not the SimSwap GitHub release: DF_RAP's code expects that ArcFace format.
  The script checks SHA-256 sums and will reject other versions.
- StarGAN weights are not needed (not part of this project).

**AdaFace** (second independent judge):

| What | Link | Put it at |
|---|---|---|
| AdaFace IR-101 WebFace12M (1.5 GB) | [Drive file](https://drive.google.com/file/d/1dswnavflETcnAuplZj1IOKKP0eM8ITgT/view?usp=sharing) (row "R100 WebFace12M" of the [AdaFace README](https://github.com/mk-minchul/AdaFace)) | `external/AdaFace/pretrained/adaface_ir101_webface12m.ckpt` (create `pretrained/`) |

- The file is a training checkpoint, mostly the classification head. On first use `src/metrics.py` extracts the
  recognition backbone into `adaface_ir101_webface12m_backbone.pt` (~250 MB) next to it, so later loads are fast.
- The script checks its SHA-256 (an interrupted Drive download is the usual cause of a mismatch).

The third judge, **FaceNet**, needs no manual download: `facenet-pytorch` fetches its weights (~110 MB) to
`~/.cache/torch` on first use.

### 4. Download our dataset: CelebA-HQ (manual)

| What | Link | Put it at |
|---|---|---|
| **CelebAMask-HQ.zip** (CelebA-HQ images at 1024×1024 + the CelebA-HQ → CelebA mapping file) | Google Drive link in the [CelebAMask-HQ README](https://github.com/switchablenorms/CelebAMask-HQ) | `data/CelebAMask-HQ.zip` |
| CelebA identity labels `Anno/identity_CelebA.txt` | Google Drive link on the [CelebA page](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html) | `data/celeba/Anno/identity_CelebA.txt` |
| CelebA attributes `Anno/list_attr_celeba.txt` (gender `Male`, age `Young`, for matched pairs) | same Drive folder (`Anno/`) | `data/celeba/Anno/list_attr_celeba.txt` |

- We use CelebAMask-HQ as the source of CelebA-HQ because it also contains `CelebA-HQ-to-CelebA-mapping.txt`, which links
  every CelebA-HQ image to its CelebA file. That gives the identity of each image (for identity-disjoint splits).
- DF-RAP's OSN-transmission dataset (ComGAN's training set) is **not** needed. We used it once to check its overlap with
  CelebA-HQ: it *is* CelebA-HQ (29,988 / 30,000 images), and we keep all images on purpose (PROJECT.md §4.2).
- Leave the zip as it is (`setup_dfrap.sh` extracts it). The masks in it are not used.
- From CelebA we only need these two annotation files. The CelebA images themselves (`img_align_celeba.zip`) are not needed.
- Everything runs in the single `dfrap` env, including AdaFace and FairFace.

### 5. Finish the setup and build the 256×256 image set

```bash
bash scripts/setup_dfrap.sh               # extracts the zips, verifies the weights, reports what is missing
python scripts/prepare_celebahq.py        # → data/celebahq_256/*.png + _index.csv (CelebA file, identity)
```

Both are safe to re-run. `setup_dfrap.sh` also tells DF_RAP's own git to ignore the downloads, so VS Code's view of
the `external/DF_RAP` repository only shows real edits to its code (there should be none: we use DF_RAP as released).

### Demographic labels (already in the repo)

`data/celebahq_256/_demographics.csv` holds, per image, CelebA's gender/age and the ethnicity predicted by the
[FairFace](https://github.com/joojs/fairface) classifier (4- and 7-class models, one label per person). It is raw model output: the final
label used for matched pairs is `demographics.load_demographics()["ethnicity"]` (`src/demographics.py`), where the
conflicts between the two models are resolved by rules set by manual inspection (`notebooks/02_demographic_labels.ipynb`). It is committed, so **you don't need FairFace**. To regenerate it (method: PROJECT.md §4.2):

| What | Link | Put it at | SHA-256 |
|---|---|---|---|
| FairFace 4-class | [Drive file](https://drive.google.com/file/d/1fUJSLseDpgilArB_YKep9PnsR7QrPW5I/view) | `external/FairFace/fairface_alldata_4race_20191111.pt` | `c6b3494eb17d1f02a9c9e0931cb03d0f1be80a2b7400ff6b8e20e6ec435deef3` |
| FairFace 7-class (comparison only) | [Drive file](https://drive.google.com/file/d/11y0Wi3YQf21a_VcspUV4FwqzhMcfaVAB/view) | `external/FairFace/res34_fair_align_multi_7_20190809.pt` | `37f2e74c0e7da196f8edd7dae0c88cffdbef7923beebebcc27381f0ad0fdb2c1` |

then `python scripts/annotate_demographics.py` (a few minutes on GPU). No extra packages: dlib is not needed.

### 6. Verify

```bash
python scripts/smoke_test.py
```

This runs the SimSwap half of DF_RAP's demo through `src/dfrap_api.py` (~10 s on GPU, ~1 min on CPU). It should print
ArcFace identity similarities of `clean 0.723 | fb: pgd 0.672 | fb: DF-RAP 0.334`, and roughly 0.15–0.35 for the freshly
computed `pgd` / `DF-RAP` shields (these vary slightly between runs and devices). In words: both shields break the swap,
Facebook compression erases plain PGD, and DF-RAP survives it.

Then open `notebooks/01_baseline_visual.ipynb` with the `dfrap` kernel and run all cells (~2 min on GPU). It shows swaps
of 3 CelebA-HQ sources (clean / PGD / DF-RAP / PGD-EOT) at the 8 JPEG qualities of the sweep, scored with FaceNet,
AdaFace and ArcFace. The first run downloads the FaceNet weights (~110 MB, to `~/.cache/torch`) and caches AdaFace's
backbone next to its checkpoint.

You can also open `external/DF_RAP/demo.ipynb` with the `dfrap` kernel (GPU only). Its StarGAN lines (`stargan_model()`,
`stargan_*`) fail because we don't download StarGAN; comment them out. Note that it overwrites the example images in
`external/DF_RAP/data/images/adv/`.

## Using DF_RAP from our code

Import it only through `src/dfrap_api.py` (see its docstring for the conventions):

```python
import dfrap_api as api                        # with <repo>/src on sys.path
simG = api.load_simswap(); ComG, ComG_woj = api.load_comgan()
x, t = api.load_source("data/celebahq_256/00000.png"), api.load_target(api.T_SH)
x_adv = api.shield(x, t, simG, ComG, ComG_woj, comgan=True, seed=0)    # DF-RAP; comgan=False → plain PGD
sw = api.swap(x_adv, t, simG)
```

## Third-party code, models and data (please cite)

We build on the repositories, models and datasets below. Each row gives the citation its authors ask for (from their
README or project page); the BibTeX of every entry is in [report/references.bib](report/references.bib), under the key shown.

| What | Used for | Source | Cite | Licence / terms |
|---|---|---|---|---|
| **DF-RAP** (code + ComGAN weights) | The audited shield; also ships SimSwap, ArcFace and DiffJPEG | [ZOMIN28/DF_RAP](https://github.com/ZOMIN28/DF_RAP) @ `14eb38f` | Qu et al., *DF-RAP: A Robust Adversarial Perturbation for Defending against Deepfakes in Real-World Social Network Scenarios*, IEEE TIFS 19, 2024 (`qu2024dfrap`) | CC BY-NC-SA 4.0, academic research only |
| **SimSwap** (224 "people" checkpoint, via DF_RAP) | The face-swapper under attack | [neuralchen/SimSwap](https://github.com/neuralchen/SimSwap) | Chen et al., *SimSwap: An Efficient Framework For High Fidelity Face Swapping*, ACM MM 2020 (`chen2020simswap`) | see the SimSwap repo |
| **ArcFace** (SimSwap's identity encoder) | Optimistic judge | via DF_RAP / SimSwap; [deepinsight/insightface](https://github.com/deepinsight/insightface) | Deng et al., *ArcFace: Additive Angular Margin Loss for Deep Face Recognition*, CVPR 2019 (`deng2019arcface`) | see the insightface repo |
| **DiffJPEG** (vendored in DF_RAP) | Differentiable JPEG inside ComGAN and the PGD-EOT shield | [mlomnitz/DiffJPEG](https://github.com/mlomnitz/DiffJPEG) | The repo (`diffjpegcode`) and the paper it is based on: Shin and Song, *JPEG-resistant Adversarial Images*, NIPS 2017 MLSec workshop (`shin2017jpeg`) | see the DiffJPEG repo |
| **AdaFace** IR-101 WebFace12M | Second independent judge (`net.py` only) | [mk-minchul/AdaFace](https://github.com/mk-minchul/AdaFace) @ `c60eaa7` | Kim, Jain, Liu, *AdaFace: Quality Adaptive Margin for Face Recognition*, CVPR 2022 (`kim2022adaface`) | MIT |
| **FaceNet** (`facenet-pytorch==2.5.3`, `vggface2` weights) | Main judge | [timesler/facenet-pytorch](https://github.com/timesler/facenet-pytorch) (`esler2019facenetpytorch`); weights ported from [davidsandberg/facenet](https://github.com/davidsandberg/facenet) (`sandberg2018facenet`) | The repo's references: Schroff et al., *FaceNet*, CVPR 2015 (`schroff2015facenet`); Cao et al., *VGGFace2*, FG 2018 (`cao2018vggface2`) | MIT (facenet-pytorch) |
| **FairFace** (4- and 7-class ResNet-34) | Ethnicity labels for matched pairs (weights deleted after labelling) | [dchen236/FairFace](https://github.com/dchen236/FairFace) @ `74b4f93`, weights from [joojs/fairface](https://github.com/joojs/fairface) | Kärkkäinen and Joo, *FairFace: Face Attribute Dataset for Balanced Race, Gender, and Age for Bias Measurement and Mitigation*, WACV 2021 (`karkkainen2021fairface`) | CC BY 4.0 |
| **CelebA-HQ** (CelebAMask-HQ release) | Source and target images | [switchablenorms/CelebAMask-HQ](https://github.com/switchablenorms/CelebAMask-HQ) | Lee et al., *MaskGAN: Towards Diverse and Interactive Facial Image Manipulation*, CVPR 2020 (`lee2020maskgan`); Karras et al., *Progressive Growing of GANs*, ICLR 2018 (`karras2018progressive`) | Non-commercial research and education only |
| **CelebA** annotations (identities, `Male`, `Young`) | Identity-disjoint splits, gender and age | [CelebA project page](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html) | Liu et al., *Deep Learning Face Attributes in the Wild*, ICCV 2015 (`liu2015celeba`) | Non-commercial research only |
| **LPIPS** (`lpips==0.1.4`, AlexNet, LPIPS v0.1) | Shield visibility; purifier loss | [richzhang/PerceptualSimilarity](https://github.com/richzhang/PerceptualSimilarity) | Zhang et al., *The Unreasonable Effectiveness of Deep Features as a Perceptual Metric*, CVPR 2018 (`zhang2018lpips`) | BSD-2-Clause |
| **Pillow** 8.4.0 | Evaluation JPEG (4:2:0) | [python-pillow/Pillow](https://github.com/python-pillow/Pillow) | `pillow` (no official citation) | HPND |
