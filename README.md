# Deepfake Shield Audit
Is social-media compression a vulnerability factor for anti-deepfake shields?
We audit DF-RAP against SimSwap under compression, and train a U-Net to strip the shield.
Project context, methods and decisions: [PROJECT.md](PROJECT.md). Short proposal for the supervisor: [docs/proposal/proposal.pdf](docs/proposal/proposal.pdf) (source: `proposal.html`).

## Pipeline
CelebA-HQ (256) -> DF-RAP (shield) -> JPEG compression -> U-Net (purify) -> SimSwap -> FaceNet / ArcFace (score)

## Setup

Requirements: Linux (or WSL2), ~25 GB of disk, an **NVIDIA GPU** recommended (~3 GB VRAM).
Everything also runs on CPU through `src/dfrap_api.py`, which is fine for small tests but too slow for the experiments.

Target layout. Only our own code and results are tracked; everything else is git-ignored:

```
deepfake-shield-audit/
├── PROJECT.md  README.md  requirements.txt
├── docs/proposal/  proposal.html (source) · proposal.pdf
├── scripts/  setup_dfrap.sh · prepare_celebahq.py · smoke_test.py
├── src/      dfrap_api.py   ← the only module that imports DF_RAP
│             compression.py (JPEG) · metrics.py (FaceNet / ArcFace)
├── notebooks/ 01_baseline_visual.ipynb
├── results/                 ← result CSVs + final figures (committed)
├── DF_RAP/                  ← upstream repo, set up by scripts/setup_dfrap.sh (ignored)
│   ├── checkpoints/ComGAN/ComG_model.pt
│   ├── SimSwap/arcface_model/arcface_checkpoint.tar
│   ├── SimSwap/checkpoints/people/latest_net_G.pth   (+ the other files of that folder)
│   └── data/OSN-transmission_mini_CelebA/            (ComGAN's training set = CelebA-HQ, see PROJECT.md §4.2)
├── data/                    ← ignored
│   ├── CelebAMask-HQ/       CelebA-HQ-img/ (30k × 1024²) + CelebA-HQ-to-CelebA-mapping.txt
│   ├── celeba/Anno/         identity_CelebA.txt · list_attr_celeba.txt
│   └── celebahq_256/        our 256×256 PNGs + _index.csv (made by prepare_celebahq.py)
└── outputs/                 ← generated images: shields, swaps (ignored)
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

### 2. Clone DF_RAP

```bash
bash scripts/setup_dfrap.sh
```

The first run clones DF_RAP at the pinned commit into `DF_RAP/`, then stops with `✘ missing ...`.
That is expected. The weights go *inside* `DF_RAP/`, so it has to exist first.

### 3. Download the DF-RAP weights and dataset (manual, Google Drive / GitHub)

| What | Link | Put it at |
|---|---|---|
| ComGAN & PertG | [Drive file](https://drive.google.com/file/d/18opqlLzn5MCTboKkwcq58sSdkxKE3WOU/view?usp=drive_link) | `DF_RAP/checkpoints/checkpoints.zip` |
| ArcFace | [SimSwap (old) Drive folder](https://drive.google.com/drive/folders/1tGqLa87UogpMoDbzthsclIcL52-jHbk_?usp=drive_link) | `DF_RAP/SimSwap/arcface_model/arcface_checkpoint.tar`. **Do not extract**: despite the `.tar`, it is a PyTorch file |
| SimSwap generator | same Drive folder | `DF_RAP/SimSwap/checkpoints/people/` (folder with `latest_net_G.pth`, `latest_net_D1/D2.pth`, `opt.txt`, …) |
| OSN-transmission mini CelebA (5.5 GB) | [GitHub](https://github.com/ZOMIN28/OSN-transmission_mini_CelebA) | `DF_RAP/data/OSN-transmission_mini_CelebA.zip` |

- Leave the zips as they are: `setup_dfrap.sh` extracts them to the right place.
- Use the **Google Drive "old" SimSwap weights**, not the SimSwap GitHub release: DF_RAP's code expects that ArcFace format.
  The script checks SHA-256 sums and will reject other versions.
- The OSN dataset goes in `DF_RAP/data/`, **not** `DF_RAP/SimSwap/data/`.
- StarGAN weights are not needed (not part of this project).

### 4. Download our dataset: CelebA-HQ (manual)

| What | Link | Put it at |
|---|---|---|
| **CelebAMask-HQ.zip** (CelebA-HQ images at 1024×1024 + the CelebA-HQ → CelebA mapping file) | Google Drive link in the [CelebAMask-HQ README](https://github.com/switchablenorms/CelebAMask-HQ) | `data/CelebAMask-HQ.zip` |
| CelebA identity labels `Anno/identity_CelebA.txt` | Google Drive link on the [CelebA page](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html) | `data/celeba/Anno/identity_CelebA.txt` |
| CelebA attributes `Anno/list_attr_celeba.txt` (gender `Male`, age `Young`, for matched pairs) | same Drive folder (`Anno/`) | `data/celeba/Anno/list_attr_celeba.txt` |

- We use CelebAMask-HQ as the source of CelebA-HQ because it also contains `CelebA-HQ-to-CelebA-mapping.txt`, which links
  every CelebA-HQ image to its CelebA file. That gives the identity of each image (for identity-disjoint splits).
- No need to check the overlap with ComGAN's training set: we already did. The OSN set *is* CelebA-HQ (29,988 / 30,000
  images), and we keep all images on purpose (PROJECT.md §4.2).
- Leave the zip as it is (`setup_dfrap.sh` extracts it). The masks in it are not used.
- From CelebA we only need these two annotation files. The CelebA images themselves (`img_align_celeba.zip`) are not needed.
- Everything runs in the single `dfrap` env, including the later FairFace and AdaFace models (their weights will be added to
  this table when the code that uses them lands).

### 5. Finish the setup and build the 256×256 image set

```bash
bash scripts/setup_dfrap.sh               # extracts the zips, verifies the weights, reports what is missing
python scripts/prepare_celebahq.py        # → data/celebahq_256/*.png + _index.csv (CelebA file, identity)
```

Both are safe to re-run. `setup_dfrap.sh` also tells DF_RAP's own git to ignore the downloads, so VS Code's view of
the `DF_RAP` repository only shows real edits to its code (there should be none: we use DF_RAP as released).

### 6. Verify

```bash
python scripts/smoke_test.py
```

This runs the SimSwap half of DF_RAP's demo through `src/dfrap_api.py` (~10 s on GPU, ~1 min on CPU). It should print
ArcFace identity similarities of `clean 0.723 | fb: pgd 0.672 | fb: DF-RAP 0.334`, and roughly 0.15–0.35 for the freshly
computed `pgd` / `DF-RAP` shields (these vary slightly between runs and devices). In words: both shields break the swap,
Facebook compression erases plain PGD, and DF-RAP survives it. The image grid is written to `outputs/smoke/smoke_grid.png`.

Then open `notebooks/01_baseline_visual.ipynb` with the `dfrap` kernel and run all cells (~1 min on GPU). It shows swaps
of 3 CelebA-HQ sources (clean / PGD / DF-RAP) at several JPEG qualities, scored with FaceNet and ArcFace. The first run
downloads the FaceNet weights (~110 MB, to `~/.cache/torch`).

You can also open `DF_RAP/demo.ipynb` with the `dfrap` kernel (GPU only). Its StarGAN lines (`stargan_model()`,
`stargan_*`) fail because we don't download StarGAN; comment them out. Note that it overwrites the example images in
`DF_RAP/data/images/adv/`.

## Using DF_RAP from our code

Import it only through `src/dfrap_api.py` (see its docstring for the conventions):

```python
import dfrap_api as api                        # with <repo>/src on sys.path
simG = api.load_simswap(); ComG, ComG_woj = api.load_comgan()
x, t = api.load_source("data/celebahq_256/00000.png"), api.load_target(api.T_SH)
x_adv = api.shield(x, t, simG, ComG, ComG_woj, comgan=True, seed=0)    # DF-RAP; comgan=False → plain PGD
sw = api.swap(x_adv, t, simG)
```
