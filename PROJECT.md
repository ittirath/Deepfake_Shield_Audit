# Breaking the Shield — Project Context & Documentation

> **Attacker-side audit of DF-RAP against the SimSwap face-swapper.**
> Can social-media compression and a learned purifier defeat anti-deepfake protection?
>
> ML for Science (EPFL) · group of 3 · living document — update the *Status* and *Decision log* sections as work progresses.
> Last updated: 2026-11-14 (proposal v3 + supplementary realism checks; §8 synced with the setup on `main`)

---

## 0. TL;DR for new contributors (and Claude Code)

- **What we study:** DF-RAP adds an invisible adversarial perturbation ("shield") to a face photo so that SimSwap cannot use it to make a deepfake. DF-RAP claims robustness to social-media compression. We test **(RQ1)** how much JPEG compression weakens the shield and **(RQ2)** whether a learned purifier (U-Net) can remove what survives.
- **We do not train DF-RAP, ComGAN or SimSwap.** All three are pretrained and frozen. The shield δ is computed per image by 10 PGD steps (no weights are learned).
- **Evaluation compression = real JPEG (Pillow)**, never ComGAN (the shield was optimised through ComGAN → circular).
- **Main judge = FaceNet** (independent). **ArcFace = second, optimistic judge** (it is the network the shield attacks).
- **Dataset = CelebA-HQ at 256×256**, all 30k images. They are also ComGAN's training images (OSN-transmission dataset); this overlap is checked and accepted (§4.2).
- **Pixel ranges (DF-RAP's code):** source images, shields and swaps in **[-1, 1]**; SimSwap's **target** input in **[0, 1]**. Images are stored as 8-bit PNG between stages. All DF-RAP calls go through `src/dfrap_api.py`.

---

## 1. Motivation

One-shot face-swappers such as **SimSwap** need a single photo to transplant a person's identity onto any target face; social media is the obvious source of such photos. **Proactive defences** add an imperceptible adversarial perturbation (a "shield") to a photo before upload so that a face-swapper fed with it produces a broken or wrong-identity result. Platforms, however, re-encode uploads with lossy compression, which removes much of the high-frequency structure such perturbations rely on.

**DF-RAP** (Qu et al., TIFS 2024) optimises the shield *through* a learned model of real platform compression (**ComGAN**). Without compression it is highly effective on SimSwap (≈99 % defence success rate on CelebA-HQ, Huang et al. 2025). Under compression, defender-side studies report that its protection on SimSwap is barely better than plain PGD (identity similarity ≈0.36 vs ≈0.37; EOLT, arXiv 2512.07228), and that DF-RAP degrades least as compression strengthens but is weak to begin with (DCT-SAP, Feng & Huang, TCSVT 2026). These works respond by building **stronger shields**.

**Our angle (gap):** the complementary **attacker** view — can an adversary **remove** an existing compression-aware shield, using compression as a free first step and a learned purifier as the second? Purification of protective perturbations is studied for art/diffusion protections (IMPRESS; Hönig et al. 2025) but underexplored for compression-robust face-swap shields. If a cheap purifier re-enables the swap, users of such shields have a false sense of security.

> Wording note: claim "underexplored for compression-robust face-swap shields", **not** "first time" / "not explored".

---

## 2. Research questions

- **RQ1** — To what extent does realistic social-media (JPEG) compression degrade DF-RAP's protection against SimSwap face swapping?
- **RQ2** — Can a learned purifier remove the protection that survives compression, and at what cost to image quality?

RQ1 is a controlled measurement; RQ2 is the novel contribution. Both outcomes are informative (if the purifier fails, DF-RAP is more robust than defender-side results suggest).

---

## 3. Background needed to read the code

### 3.1 SimSwap (Chen et al., ACM MM 2020)
- **ArcFace** turns the source face (resized to 112×112) into a 512-d L2-normalised identity vector $z_{id}$.
- The **generator** encodes the target face $t$ and overwrites its identity with AdaIN blocks:
  $\mathrm{AdaIN}(h, z_{id}) = \sigma(z_{id})\,\frac{h-\mu(h)}{\sigma(h)} + \mu(z_{id})$, then decodes the swap $S(x,t)$.
- **Important:** `fsModel.forward(img_id, img_att, latent_id, latent_att, for_G)` calls `self.netG.forward(img_att, latent_id)` — the generator receives **only the target and the identity vector**. A shield on the source therefore acts **entirely through the ArcFace embedding**.
- We use the original 224-px "people" checkpoint (DF-RAP README calls it "SimSwap (old)"), applied to aligned crops (no face detection).

### 3.2 ComGAN (DF-RAP §III-C)
- Purpose: a **differentiable stand-in for real platform compression** (real OSNs are black boxes, cannot backprop through them).
- **Generator CG** = U-Net with residual blocks (`net/ComGAN.py: ComGenerator`) **+ PDJB** (prior-based differentiable JPEG block). PDJB applies real JPEG maths with a smooth rounding (`DiffJPEG/utils.py: diff_round`); the quality factor `q` is **re-sampled at every forward pass** from measured platform statistics (`data/qf.txt`: QF 71–100, e.g. 92 ≈ 23 %, 85 ≈ 22 %, 80 ≈ 22 %, 100 = no JPEG ≈ 13 %).
- `ComG` = with PDJB (`isJPEG=True`); `ComG_woj` = **w**ith**o**ut **J**PEG. Both are in `checkpoints/ComGAN/ComG_model.pt` (a dict of full pickled modules).
- **Training (not in the repo, only described in the paper — Algorithm 1):** CG/CD trained as a GAN on the 30k OSN-transmission pairs with
  $\mathcal{L}_{CG} = \mathcal{L}_{DAC} + \lambda_1\mathcal{L}_{adv} + \lambda_2\mathcal{L}_{MAE}$.
  **DAC** (destruction-aware constraint) compares attention heatmaps of a frozen surrogate face-reconstruction GAN (SG) on `CG(x_adv)` vs real `OSN(x_adv)`, so CG learns to *destroy perturbations like the platform does*, not just match pixels. SG and its critic are pretrained and never updated during ComGAN training.

### 3.3 DF-RAP shield generation (DF-RAP §III-D, `attack.py`)
- **Not a network.** δ is computed per image by $L_\infty$ PGD; all networks frozen; only the pixels of `X` change.
- Objective (SimSwap case):
  $\delta^\star = \arg\max_{\|\delta\|_\infty\le\epsilon} \mathrm{MSE}\big(S(\mathrm{ComG}(x+\delta), t),\ S(x,t)\big)$
- Defaults: `epsilon=0.05` on [-1,1] (≈ 6.4/255), `k=10` iterations, step `a=0.01`, random start, `balance=1.0` (only `ComG`, not `ComG_woj`).
- Because ComGAN draws a new `q` per call, PGD effectively optimises over the QF distribution (EOT-like).
- Code quirk: in the `simswap` branch `ComG(X)` is called twice per step; only the call feeding ArcFace matters.
- `PertG` / `train_pG.py` / `df-rap_Gen_stargan.pt` = a feed-forward perturbation generator for **StarGAN only** — **not used** in this project.

### 3.4 JPEG
RGB → YCbCr → chroma subsampling (usually 4:2:0) → 8×8 block DCT → quantisation $\hat F = \mathrm{round}(F / Q_q)$ (table grows as quality $q$ drops; largest at high frequencies) → entropy coding. Small high-frequency perturbations are rounded away first.

---

## 4. Methods

```
Source x → DF-RAP shield x+δ → JPEG J_q → [Purifier P_φ (RQ2)] → SimSwap S(·,t) → FaceNet / ArcFace scoring
```

### 4.1 System under test
| Component | Details |
|---|---|
| SimSwap | 224 "people" checkpoint + `arcface_checkpoint.tar` |
| DF-RAP shield | released code + ComGAN checkpoint, defaults above, `faketype="simswap"`, `comgan=True` |
| Plain PGD reference | same attack, `comgan=False` — isolates what compression-awareness adds |
| Shield target | δ computed **once per source** with fixed $t_{sh}$ = DF-RAP's `data/simswap_target/target.png`; evaluated on $t_{sh}$ **and 5 other targets** (a real user doesn't know the attacker's target) |

### 4.2 Data

| Dataset | What it is | Role in DF-RAP | Role in our project |
|---|---|---|---|
| **CelebA** (aligned) | 202,599 web-crawled celebrity faces, ≈10,177 identities, 178×218, stored as JPEG | Source of train and test images | Not used directly; provides identity labels (`identity_CelebA.txt`) behind CelebA-HQ |
| **OSN-transmission mini CelebA** | The 30,000 CelebA-HQ images at 256×256 (verified, see below); 7,500 each uploaded/downloaded via Facebook, Twitter, WeChat, Weibo; (original, transmitted) pairs; each original went through **one** platform | **ComGAN's training data** | Not used in the main experiments (overlap accepted, see below). *(Supplementary: JPEG-fit check, §7)* |
| **CelebA-HQ** | 30,000 images selected from CelebA, re-cropped and enhanced (Karras et al. 2018), 1024×1024; we use the CelebAMask-HQ release (high-quality JPEG + mapping to CelebA) | Not used | **Our source and target images**, downscaled to 256×256 |

**Why CelebA-HQ**
- **(Near-)uncompressed starting point** — CelebA files are small 178×218 JPEGs, so a sweep would measure re-compression. The CelebAMask-HQ files are high-quality JPEGs at 1024², and the 4× downscale to 256 removes most block artefacts.
- **Directly comparable baseline** — the only published DF-RAP + SimSwap no-compression number (≈99 % defence success, Huang et al. 2025) is on CelebA-HQ.
- **Cleaner, tighter face crops**, closer to what SimSwap/ArcFace expect.

**Overlap with ComGAN's training set: checked 2026-11-14, accepted, no filtering.** The OSN-transmission "originals" *are* CelebA-HQ.
- 29,988 of the 30,000 CelebA-HQ images are in the OSN set, matched by CelebA file name through `CelebA-HQ-to-CelebA-mapping.txt`.
- Matched pairs have the same pixels: mean absolute difference ≈4/255 at 256², against 65–85 for unrelated faces.
- Removing the overlap (the original plan) would leave 12 images, so we keep all 30k.

Why this is acceptable (state it as a limitation in the report):
- ComGAN models *compression*, not faces: it learned what platforms do to an image. The shield δ itself is not learned; it is computed per image by PGD.
- Our evaluation compresses with real Pillow JPEG, never ComGAN (§4.3). SimSwap, FaceNet and ArcFace were not trained on the OSN set. (Our purifier does train on CelebA-HQ, but on identities disjoint from the test set, as planned.)
- Any residual effect (ComGAN approximating compression slightly better on images it was trained on) can only make DF-RAP's shield *stronger* on our images. That favours the defender, so it is conservative for our attacker-side claims, the same direction as §4.3.

Re-check it (prints 29988):
```bash
comm -12 <(awk 'NR>1{sub(/\.jpg$/,"",$3); print $3}' data/CelebAMask-HQ/CelebA-HQ-to-CelebA-mapping.txt | sort) \
         <(ls DF_RAP/data/OSN-transmission_mini_CelebA/original_images | sed 's/\.png$//' | sort) | wc -l
```

**Purifier (RQ2): no data leakage, but a distribution-shift caveat.** Leakage means information about test images
reaching training. The purifier's train and test sets are identity-disjoint within CelebA-HQ, so it never sees a test
image, and ComGAN having seen the images passes nothing about them to the purifier. However, the purifier learns to
undo δ, and δ is shaped by ComGAN's gradients. All our shields (purifier train *and* test) come from images ComGAN has
seen, while a real user's photo is unseen. This is consistent within the experiment, but transfer to unseen photos is
unknown, and for RQ2 so is the direction of any bias. Measured by supplementary check **S4** (§7).

**Splits**
- **Test:** ≈500 sources, one per identity; targets = $t_{sh}$ + 5 targets of other identities. Fixed once in `configs/pairs.csv` — never regenerate.
- **Purifier training (RQ2):** 10–20k CelebA-HQ images from identities **disjoint** from the test set.

### 4.3 Compression
- Standard **JPEG via Pillow**, assumed representative of platform compression (the core lossy step). Real platforms may add resizing/transcoding, which generally removes *more* perturbation ⇒ our robustness estimates are likely **optimistic for the defender** (conservative for our attacker-side claims). See supplementary checks (§7).
- Sweep $q \in \{\text{none}, 95, 92, 90, 85, 80, 70, 50\}$; report $q=92$ ("Facebook-like") and $q=85$ ("Twitter-like") as named points (DF-RAP's platform measurements).
- `none` = 8-bit PNG round-trip only, so all conditions share the same pixel quantisation.
- Fix and record Pillow's `subsampling` parameter (and Pillow version — encoders differ).
- **ComGAN is never used for evaluation.**

### 4.4 Metrics
Notation for a pair $(x,t)$ at quality $q$: $sw_{cl} = S(J_q(x), t)$ (unprotected), $sw_{sh} = S(J_q(x+\delta), t)$ (protected). FN = FaceNet (InceptionResNet-V1, VGGFace2, `facenet-pytorch`), 512-d L2-normalised; cos = cosine similarity.

| Metric | Definition | Question answered |
|---|---|---|
| **M1 Identity transfer** | $s_{cl} = \cos(\mathrm{FN}(sw_{cl}), \mathrm{FN}(x))$; $s_{sh} = \cos(\mathrm{FN}(sw_{sh}), \mathrm{FN}(x))$ | Does the swap look like the source person? $s_{cl}$ = achievable ceiling at this $q$ |
| **Protection index** (main) | $\mathrm{PI}(q) = (\bar s_{cl} - \bar s_{sh}) / \bar s_{cl}$ (ratio of means over pairs) | Fraction of achievable identity transfer removed by the shield; normalised for compression degrading the swap itself. ≈1 works, ≈0 broken |
| **Success rate** (headline) | fraction of pairs with $s_{sh} < \tau$; $\tau$ at FAR = 1e-3 on genuine/impostor CelebA-HQ pairs | Would face recognition reject the swap as the source? |
| **M2 Shield effect** | $d = \cos(\mathrm{FN}(sw_{sh}), \mathrm{FN}(sw_{cl}))$; report $1 - \bar d(q)$ | Did the shield change the swap's identity vs the attacker's intended output **at the same q**? Compression-normalised by construction |
| **ArcFace judge** (optimistic) | all of the above with ArcFace (own $\tau_{AF}$) | Shield attacks ArcFace directly; gap $\mathrm{PI}_{AF} - \mathrm{PI}_{FN}$ = protection specific to the attacked network |
| **Prior-work metrics** | mean L1 $\|sw_{sh} - sw_{cl}\|_1$; defence success rate (Huang et al.) | Comparability with published numbers |
| **Visibility / fidelity** | PSNR, SSIM, LPIPS: $x$ vs $x+\delta$; $x$ vs purifier output | Shield invisible? Purification preserves image? |

- Always compare against FN/AF of the **clean original** $x$ (the impersonated person).
- Bootstrap 95 % CIs (resample pairs, ~1,000×). Fix $\tau_{FN}$, $\tau_{AF}$ and the PI "broken" threshold (e.g. 0.1) **before** running experiments.
- FaceNet input: resize to 160×160; `facenet-pytorch` standardisation is $(x-127.5)/128$ ≈ [-1,1], which matches DF-RAP tensors — verify range before trusting numbers.

### 4.5 Full pipeline (pseudocode)

```text
# ── 0. Setup (once) ─────────────────────────────────────────────────────
test_src, train_src = split_by_identity(CelebA_HQ_256)
pairs  = fixed list of (x, t) for x in test_src, t in {t_sh} ∪ 5 targets   # configs/pairs.csv
tau_FN, tau_AF = calibrate(genuine/impostor pairs, FAR=1e-3)
Q = [none, 95, 92, 90, 85, 80, 70, 50]

# ── 1. Shields (once per source; nets frozen, only δ is optimised) ─────
for x in test_src:
    x_adv[x] = png8( x + DF-RAP(x, t_sh) )      # PGD through ComGAN → SimSwap
    x_pgd[x] = png8( x + PGD(x, t_sh) )         # reference without ComGAN
    log visibility: PSNR/SSIM/LPIPS(x, x_adv), (x, x_pgd)

# ── 2. RQ1: compression sweep ─────────────────────────────────────────
for (x, t) in pairs:
  e_x = {FN: FN(x), AF: AF(x)}                   # reference: clean original
  for q in Q:
    sw_cl = S(J_q(x), t)                         # C0 (q=none) / C1
    for shield in [x_adv, x_pgd]:
      sw_sh = S(J_q(shield[x]), t)               # C2 (q=none) / C3
      for J in [FN, AF]:                         # independent / optimistic judge
        s_cl = cos(J(sw_cl), e_x[J])             # M1 ceiling
        s_sh = cos(J(sw_sh), e_x[J])             # M1 attacker success
        d    = cos(J(sw_sh), J(sw_cl))           # M2 shield effect
      l1 = |sw_sh − sw_cl|₁                      # prior-work metric
      log row(pair, t, shield, q, s_cl, s_sh, d, l1)

aggregate per (shield, q, judge): PI, success rate, 1 − d̄, L1, bootstrap CIs
→ RQ1:   PI(q) and success(q) curves; breaking point = highest q with PI < 0.1
→ Check: DF-RAP at q=none ≈ 99% defence success (Huang et al.)

# ── 3. RQ2: purifier training (identity-disjoint train_src) ───────────
for x in train_src:  store (x, png8(x + DF-RAP(x, t_sh)))
train U-Net P_φ (residual: P(x̃) = x̃ − r_φ(x̃)):
    q ~ Q;  x̃ = J_q(x_adv)   (with prob. p: x̃ = J_q(x), so clean inputs stay intact)
    L = λ1·|P(x̃) − x|₁ + λ2·LPIPS(P(x̃), x) + λ3·(1 − cos(AF(P(x̃)), AF(x)))

# ── 4. RQ2: evaluation on test pairs ──────────────────────────────────
B = [P_φ, extra JPEG, Gaussian blur, median, FBCNN, DiffPure]
for (x, t) in pairs:
  for q in Q:
    sw_cl = S(J_q(x), t)
    for b in B:
      sw_pu = S(b(J_q(x_adv[x])), t)             # C4 (P_φ) / C5 (baselines)
      s_pu  = cos(FN(sw_pu), FN(x));  d_pu = cos(FN(sw_pu), FN(sw_cl))   # + AF
      log fidelity: PSNR/SSIM/LPIPS(b(J_q(x_adv[x])), x)
    sanity:   S(P_φ(J_q(x)), t)  vs  sw_cl          # C6: clean images unharmed
    unseen:   S(P_φ(J_q(x_pgd[x])), t)             # C7: shield not seen in training
→ RQ2: PI / success vs q for compressed (C3) vs compressed + purified (C4);
       P_φ vs baselines at q = 92, 85; fidelity cost; qualitative grid
```

### 4.6 Conditions
| ID | Source fed to SimSwap | Purpose |
|---|---|---|
| C0 | $x$ | Upper bound of identity transfer |
| C1 | $J_q(x)$ | Control: compression alone; reference for PI and M2 |
| C2 | $x+\delta$ | Shield without compression; reproduction check |
| C3 | $J_q(x+\delta)$ | **RQ1** — passive degradation (DF-RAP and plain PGD) |
| C4 | $P_\phi(J_q(x+\delta))$ | **RQ2** — active removal |
| C5 | $b(J_q(x+\delta))$, $b$ ∈ baselines | Is a learned purifier needed? |
| C6 | $P_\phi(J_q(x))$ | Sanity: purifier doesn't damage clean images |
| C7 | $P_\phi(J_q(x+\delta_{PGD}))$ | Generalisation to a shield unseen in training |

### 4.7 Purifier (RQ2)
- **U-Net** (encoder–decoder with skip connections), **residual** output $P(\tilde x) = \tilde x - r_\phi(\tilde x)$.
- **Threat model:** DF-RAP is public ⇒ attacker can generate (shielded, clean) pairs (white-box access to the shield, not to the victim's photo).
- ArcFace term in the loss targets what SimSwap uses; **evaluation uses FaceNet** so the purifier isn't judged by a network it was trained against.
- JPEG is applied to inputs only (no gradient through JPEG needed) — Pillow or a precomputed cache is fine.
- Baselines: extra JPEG, Gaussian/median blur, **FBCNN** (pretrained JPEG-artefact removal), **DiffPure** (noise partway, denoise with a pretrained diffusion model; slow → subset).

---

## 5. Plan
| Phase | Work | Exit criterion |
|---|---|---|
| 1 | Set up DF-RAP + SimSwap + ComGAN; run demo (SimSwap cells only); build CelebA-HQ 256 test set; fix `pairs.csv`; calibrate τ; implement metrics; run C0–C2 | C2 consistent with ≈99 % defence success (Huang et al.) |
| 2 | JPEG sweep (C1, C3) for DF-RAP and plain PGD; FaceNet + ArcFace judges | PI / success-vs-q curves with CIs (RQ1) |
| 3 | Generate purifier training data; train U-Net; baselines; C4–C7 | Purifier vs baselines comparison (RQ2) |
| S | Supplementary realism checks (§7), if time allows | — |

---

## 6. Open questions for the supervisor
1. Shield target protocol: δ once per source with fixed $t_{sh}$ and evaluated on unseen targets (current choice), or per (source, target) pair as a best case?
2. Is a purifier trained with white-box access to DF-RAP an acceptable threat model, or should the main result be on an unseen shield?
3. Should a stronger defender (PGD-EOT, or EOLT if code is available) also be audited?
4. Requirements for reporting an attack on a privacy protection (e.g. not releasing purifier weights)?
5. Is it acceptable to keep the overlap with ComGAN's training set (§4.2)? OSN set = CelebA-HQ, so there is no clean alternative within CelebA-HQ.

---

## 7. Supplementary material (only if time allows)

**Why:** real platforms are more than JPEG — possible resizing (low-pass), custom quantisation tables, double compression, transcoding (HEIF/WebP), and size-dependent behaviour (small images may be left untouched; DF-RAP stitched faces into mosaics before uploading). Note: DF-RAP's DAC argument is about *learned* pixel-matching approximators failing to destroy perturbations, not about JPEG itself — real JPEG quantisation is the dominant destructive step, which is why ComGAN embeds a JPEG block.

| Check | How | Cost |
|---|---|---|
| **S1 More realistic simulation** | Add chroma subsampling 4:2:0 explicitly and a "downscale → JPEG" variant to the sweep | Low |
| **S2 How much of OSN does JPEG explain?** | On the OSN-transmission (original, transmitted) pairs, per platform find the $q$ minimising the error between $J_q(\text{orig})$ and the transmitted image; report fitted $q$ and residual error | Low (no uploads) |
| **S3 Real-upload validation** | Upload ~100 shielded images (stitched into mosaics) to 1–2 platforms, download, crop back; compare PI(real) with PI(JPEG at fitted $q$) | Medium (manual) |
| **S4 Seen vs unseen by ComGAN** | Repeat C2/C3 (shield alone) and C4 (purifier trained on CelebA-HQ only) on ~1–2k **FFHQ** images at 256: same Karras alignment as CelebA-HQ, high quality, never seen by ComGAN. Gap in PI(q) / success rate vs the CelebA-HQ test set = effect of ComGAN having seen our images (§4.2). Fallback: plain CelebA images not in CelebA-HQ, with the caveat that quality and crop differ too (178×218 JPEG, upscaled) | Low–medium (download + rerun) |

Report wording if not done: *"We model platform compression as standard JPEG over a quality-factor sweep, the core lossy step of social-media pipelines. Real platforms may add resizing or transcoding, which generally removes further perturbation; our estimates of shield robustness are therefore likely optimistic for the defender."*

---

## 8. Engineering notes (setup, environment, code facts)

### 8.1 Environment
- Conda env **`dfrap`**: Python **3.8**, DF-RAP's pinned stack (`torch==1.10.2+cu113`, `torchvision==0.11.3+cu113`, `torchaudio==0.10.2+cu113`, `numpy==1.19.5`, `matplotlib==3.3.4`, `opencv-python==4.5.5.64`, `Pillow==8.4.0`, `tqdm==4.58.0`) plus ours, all pinned in `requirements.txt` (which includes the PyTorch cu113 index): `facenet-pytorch==2.5.3`, `lpips==0.1.4`, `scikit-image==0.19.3`, `scipy==1.7.3`, `pandas==1.3.5`, `ipykernel==6.29.5`.
- **Never install unpinned extras:** e.g. `facenet-pytorch` 2.6+ requires torch 2.2 and numpy ≥ 1.24 and silently breaks the env.
- torch 1.10 wheels exist only for Python ≤ 3.9; CUDA 11.3 supports up to sm_86 (V100, A100, RTX 20/30xx), **not** H100 / L40S → check the cluster's GPUs.
- Record versions used (`pip freeze > results/env_used.txt`), especially Pillow (JPEG encoder differences).

### 8.2 Repo layout
```
repo/
├── PROJECT.md                # this file
├── README.md                 # setup: conda env → downloads → scripts → smoke test
├── requirements.txt          # pinned (see 8.1)
├── scripts/
│   ├── setup_dfrap.sh        # clone DF_RAP at pinned commit, extract zips, verify weights (SHA-256), check data
│   ├── prepare_celebahq.py   # CelebA-HQ 1024 → 256 PNG + _index.csv (CelebA file, identity)
│   └── smoke_test.py         # SimSwap half of DF-RAP's demo through dfrap_api (GPU or CPU)
├── notebooks/
│   └── 01_baseline_visual.ipynb  # C0–C3 on 3 sources × 4 targets × 6 q: swap grids, FN/AF scores, PI (sanity, not stats)
├── src/
│   ├── dfrap_api.py          # ONLY file importing DF-RAP code (absolute paths, CPU/GPU SimSwap loader)
│   ├── compression.py        # JPEG (Pillow, 4:2:0), png8 round-trip — done
│   ├── metrics.py            # FaceNet/ArcFace embedders, cos, PSNR — done; (Phase 1) PI, success rate, LPIPS/SSIM, bootstrap
│   └── purifier/             # (Phase 3) U-Net + training
├── configs/  pairs.csv (COMMIT), rq1.yaml (QFs, ε, thresholds)      # Phase 1
├── experiments/ run_rq1.py, run_rq2.py                             # Phase 2–3
├── results/                  # CSVs + final figures (commit)
├── DF_RAP/                   # gitignored, upstream repo at pinned commit 14eb38f, keeps its .git
├── data/                     # gitignored: CelebAMask-HQ/, celeba/Anno/, celebahq_256/
└── outputs/                  # gitignored: shields, swaps, smoke test
```
- Never commit data, weights or generated images (size; CelebA licence). Commit `pairs.csv`, configs, result CSVs, final figures.
- **DF_RAP is used as released — never edited, no patches.** Our code wraps it from `src/dfrap_api.py`. `setup_dfrap.sh` warns if DF_RAP's code has local edits, and writes DF_RAP's `.git/info/exclude` so that its own `git status` (and VS Code's nested-repo view) ignores our downloads.

### 8.3 Weights & checkpoints (manual downloads, see README)
| File | Where it goes | Source |
|---|---|---|
| `checkpoints.zip` → `ComGAN/ComG_model.pt` (dict with `ComG`, `ComG_woj`) | `DF_RAP/checkpoints/` (zip left as is; the script extracts it) | DF-RAP README, Google Drive |
| SimSwap 224 generator `latest_net_G.pth` (+ D1, D2, opt.txt) | `DF_RAP/SimSwap/checkpoints/people/` | DF-RAP's Drive folder "SimSwap (old)" |
| `arcface_checkpoint.tar` (a torch file — do NOT extract) | `DF_RAP/SimSwap/arcface_model/` | DF-RAP's Drive folder "SimSwap (old)" |
| PertG / StarGAN | — | **not needed** (StarGAN-only) |

`setup_dfrap.sh` verifies `ComG_model.pt`, `latest_net_G.pth` and `arcface_checkpoint.tar` by SHA-256. We use DF-RAP's Drive copies, **not** the SimSwap GitHub release 1.0: the Drive ArcFace is the dict format DF-RAP's code expects (`{'model': DataParallel(ResNet)}`, classes in `models.models`), so no alias module or format handling is needed.

### 8.4 Known code facts (verified on the `dfrap` env)
- **Hard-coded CUDA** in SimSwap's `fsModel` (`cuda:0`, `.cuda()`): bypassed by `dfrap_api.SimSwap`, which builds the same generator + ArcFace on any device; its swaps are identical to `deepfakes.simswap_model` (max diff 0.0). Everything else in DF_RAP already falls back to CPU. CPU: ≈30 s per shield (16 threads) vs ≈4–20 s on a GTX 1660 Ti.
- **Device is fixed at import** by DF_RAP's module globals (`attack.py`, `net/ComGAN.py`: cuda if available) → `dfrap_api.DEVICE` follows it; to force CPU, hide the GPU (`CUDA_VISIBLE_DEVICES=""`).
- **`weights_only`:** not used anywhere (torch 1.10 raises `TypeError` on it).
- **Relative paths** are only used at load time (SimSwap options, `data/qf.txt` read in `ComGenerator.__init__`, already in the pickle) → `dfrap_api` uses absolute paths and never `chdir`s.
- **Seeding:** PGD's random start uses `np.random` (the demo only seeds torch) and ComGAN's QF sampling uses `torch.multinomial` → seed both (`dfrap_api.shield(..., seed=)`). Even seeded, GPU runs differ slightly (cuDNN non-determinism) → generate shields once, save as PNG, reuse.
- `demo.ipynb` writes its shields into `DF_RAP/data/images/adv/`, overwriting the shipped examples.
- `SimSwap/models/base_model.py` has a Python-2 `from sets import Set` in a fallback branch; only triggers if checkpoint weights mismatch (= wrong checkpoint).
- `sys.path` must include `DF_RAP` and `DF_RAP/SimSwap` (pickled ArcFace needs `models.*` importable) — done by `dfrap_api`.

### 8.5 Key DF-RAP API (from `attack.py`, `deepfakes.py`)
```python
from attack import adv_attack
from deepfakes import simswap_fake           # simswap_fake(img_att, img_id, simG) → swap (no grad)

ComG_model = torch.load('checkpoints/ComGAN/ComG_model.pt')
ComG, ComG_woj = ComG_model['ComG'], ComG_model['ComG_woj']   # verify keys on load

x_adv = adv_attack(x, ComG, ComG_woj, model=simG, device=dev, epsilon=0.05,
                   img_att=t_sh, faketype="simswap", comgan=True)   # DF-RAP
x_pgd = adv_attack(x, ComG, ComG_woj, model=simG, device=dev, epsilon=0.05,
                   img_att=t_sh, faketype="simswap", comgan=False)  # plain PGD
```
- Tensors: `B×3×256×256`; source / shield / swap in **[-1, 1]**, target in **[0, 1]** (`processorg_simswap` uses `ToTensor` only). `src/dfrap_api.py` wraps all of this (`load_source`, `load_target`, `shield`, `swap`, `arcface_sim`).
- DF-RAP's CelebA loader does `T.Resize([256,256])` on 178×218 crops (slight stretch); for CelebA-HQ we resize 1024→256 (no stretch).
- The paper (§IV-A) swaps each source onto **five target images**; the demo uses one (`data/simswap_target/target.png`).

### 8.6 Conventions
- Save every intermediate image as **8-bit PNG** (shielded, purified) before the next stage; "q = none" = PNG round-trip.
- JPEG: Pillow `img.save(buf, "JPEG", quality=q, subsampling=<fixed>)`, reload, convert back to [-1,1].
- Log one CSV row per (pair, target, shield, q, judge[, purifier]); compute aggregates from the CSV, not inside the loop.
- Seeds fixed; QF list and thresholds in `configs/rq1.yaml`.

---

## 9. Glossary
| Term | Meaning |
|---|---|
| Shield / DF-RAP / δ | Per-image adversarial perturbation protecting a photo against deepfakes |
| OSN | Online social network (Facebook, Twitter, WeChat, Weibo, …) |
| ComGAN (CG, CD) | Learned, differentiable approximation of OSN compression (generator, discriminator) |
| PDJB | Prior-based differentiable JPEG block inside CG; samples QF from measured platform statistics |
| DAC | Destruction-aware constraint: heatmap loss making CG destroy perturbations like the OSN |
| SG | Surrogate (substitute) face-reconstruction GAN used only to train ComGAN; frozen |
| PGD / I-FGSM | Iterative signed-gradient attacks on input pixels with $L_\infty$ projection (PGD = random start) |
| EOT | Expectation over Transformation: optimise an attack averaged over random transforms |
| Purifier | Attacker's preprocessing that removes a shield (learned U-Net or baselines) |
| PI | Protection index, $(\bar s_{cl}-\bar s_{sh})/\bar s_{cl}$ |
| τ, FAR | Face-verification threshold; false-accept rate used to set it |

---

## 10. References
1. Qu, Xi, Lu, Luo, Wang, Li. *DF-RAP: A Robust Adversarial Perturbation for Defending against Deepfakes in Real-world Social Network Scenarios.* IEEE TIFS 19, 2024. Code: github.com/ZOMIN28/DF_RAP · Data: github.com/ZOMIN28/OSN-transmission_mini_CelebA
2. *Towards Robust Protective Perturbation against DeepFake Face Swapping* (EOLT). arXiv:2512.07228, 2025.
3. Feng, Huang. *Compression-Resistant Adversarial Perturbation for Real-World Proactive Defense Against Deepfakes* (DCT-SAP). IEEE TCSVT 36(4), 2026.
4. Huang, Shu, Zhou, Liu. *Disruptive Attacks on Face Swapping via Low-Frequency Perceptual Perturbations.* arXiv:2508.20595, 2025.
5. Chen, Chen, Ni, Ge. *SimSwap.* ACM MM 2020. Code: github.com/neuralchen/SimSwap
6. Deng et al. *ArcFace.* CVPR 2019 · Schroff et al. *FaceNet.* CVPR 2015 (`facenet-pytorch`: github.com/timesler/facenet-pytorch)
7. Madry et al. *PGD.* ICLR 2018 · Kurakin et al. *I-FGSM* (Adversarial examples in the physical world), 2017 · Athalye et al. *EOT.* ICML 2018
8. Hönig, Rando, Carlini, Tramèr. *Adversarial Perturbations Cannot Reliably Protect Artists from Generative AI.* ICLR 2025 · Cao et al. *IMPRESS.* NeurIPS 2023
9. Ronneberger et al. *U-Net.* MICCAI 2015 · Zhang et al. *LPIPS.* CVPR 2018
10. Jiang, Zhang, Timofte. *FBCNN.* ICCV 2021 · Nie et al. *DiffPure.* ICML 2022
11. Liu et al. *CelebA.* ICCV 2015 · Karras et al. *Progressive GANs* (CelebA-HQ). ICLR 2018 · Lee et al. *MaskGAN* (CelebAMask-HQ mapping). CVPR 2020

> Bibliographic details partly written from memory — verify against Google Scholar / DBLP before the final report.

---

## 11. Status
| Item | State |
|---|---|
| Proposal v3 | Done (this document supersedes the PDFs) |
| `dfrap` conda env | Done; GPU verified (GTX 1660 Ti, torch 1.10.2+cu113) |
| Setup script (`setup_dfrap.sh`) | Done; weights verified by SHA-256; OSN dataset extracted |
| Compat patch | Dropped — DF_RAP runs unmodified; CPU support via `src/dfrap_api.py` |
| `src/dfrap_api.py` + `scripts/smoke_test.py` | Done; demo numbers reproduced on GPU and CPU (fb: DF-RAP id-sim 0.334, fb: PGD 0.672) |
| CelebA-HQ | Done; 30k PNGs at 256² + `_index.csv`. Overlap with ComGAN's training set = 29,988/30k → accepted (§4.2) |
| `src/compression.py`, `src/metrics.py` (minimal) | Done; checked (png8 lossless, PSNR falls with q, FaceNet self-sim 1.0) |
| `notebooks/01_baseline_visual.ipynb` | Done (C0–C3, 12 pairs, sanity only). PGD's protection gone by q≈85; DF-RAP keeps PI ≈ 0.3–0.35 (FN) down to q=85 and ≈0.15 at q=50; protection only partial even at q=none (FN 0.46 vs clean 0.66 on transfer targets) |
| Phase 1 (C0–C2, full scale) | Not started: `pairs.csv`, τ calibration, PI / success rate / bootstrap |

## 12. Decision log
| Date | Decision | Reason |
|---|---|---|
| 2026-11-09 | Attacker-side audit of DF-RAP (vs detection, defender-side, recovery ideas) | Underexplored angle; public code/weights/data |
| 2026-11-09 | Two RQs: compression (passive) + purifier (active) | RQ1 measurement, RQ2 novelty |
| 2026-11-11 | Test sources must exclude ComGAN training images | Avoid test-on-train for the shield |
| 2026-11-12 | Separate `dfrap` env with DF-RAP's pinned versions | Reproduce authors' setup |
| 2026-11-14 | CelebA-HQ (256) instead of CelebA | Uncompressed start, comparable to Huang et al., cleaner crops |
| 2026-11-14 | Evaluate with Pillow JPEG, never ComGAN | ComGAN is in the shield's optimisation loop (circular) |
| 2026-11-14 | FaceNet main judge, ArcFace optimistic judge | Independence; gap is informative |
| 2026-11-14 | Add M2 (similarity to clean swap at same q) | Shield-effect view, compression-normalised |
| 2026-11-14 | δ once per source with fixed target, evaluate on 6 targets | Realistic: user doesn't know attacker's target (pending supervisor) |
| 2026-11-14 | Real-OSN vs JPEG checks → supplementary only | Time; JPEG assumed representative and conservative for our claims |
| 2026-11-14 | DF_RAP at `./DF_RAP` (ignored), used unmodified, no patches; weights from DF-RAP's Drive, checked by SHA-256 | Reproduce the authors' exact setup; the release-1.0 weights needed compat hacks that broke torch 1.10 |
| 2026-11-14 | All DF-RAP access through `src/dfrap_api.py` (own SimSwap loader) | One import point; runs on CPU for teammates without NVIDIA GPU; output identical to DF-RAP's loader |
| 2026-11-14 | CelebA-HQ from the CelebAMask-HQ release | Ships `CelebA-HQ-to-CelebA-mapping.txt` → identities for identity-disjoint splits |
| 2026-11-14 | JPEG chroma subsampling fixed to 4:2:0 explicitly (`compression.SUBSAMPLING`) | = Pillow's default and what platforms use; recorded so the encoder setting can't drift |
| 2026-11-14 | Supplementary S4: seen vs unseen by ComGAN on FFHQ | Overlap is not leakage for the purifier but may shift the shield distribution; FFHQ isolates "unseen" from image quality (plain CelebA would confound both) |
| 2026-11-14 | Keep the overlap with ComGAN's training set (supersedes 2026-11-11) | OSN set = CelebA-HQ (29,988/30k), filtering would leave 12 images; ComGAN only models compression, evaluation uses real JPEG, residual bias favours the defender (§4.2) |
