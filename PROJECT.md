# Breaking the Shield — Project Context & Documentation

> **Attacker-side audit of DF-RAP against the SimSwap face-swapper.**
> Can social-media compression and a learned purifier defeat anti-deepfake protection?
>
> ML for Science (EPFL) · group of 3 · living document — update the *Status* and *Decision log* sections as work progresses.
> Last updated: 2026-12-10 (report set up in `report/`, RQ1 written; RQ2 space reserved). Proposal v3.2 of 2026-11-20. Short version for the supervisor: `docs/proposal/proposal.html` / `.pdf`.

---

## 0. TL;DR for new contributors (and Claude Code)

- **What we study:** DF-RAP adds an invisible adversarial perturbation ("shield") to a face photo so that SimSwap cannot use it to make a deepfake. DF-RAP claims robustness to social-media compression. We test **(RQ1)** how much JPEG compression weakens the shield and **(RQ2)** whether a learned purifier (U-Net) can remove what survives.
- **We do not train DF-RAP, ComGAN or SimSwap.** All three are pretrained and frozen. The shield δ is computed per image by 10 PGD steps (no weights are learned).
- **Evaluation compression = real JPEG (Pillow)**, never ComGAN (the shield was optimised through ComGAN → circular).
- **Three judges (face recognisers):** **AdaFace** = main (since 2026-12-12; FaceNet was main before), independent, modern; **FaceNet** = second independent; **ArcFace** = optimistic (it is the network the shield attacks). Each judge has its **own threshold τ** (FAR = 1e-3 on demographically matched impostors) and impostor floor $\bar s_{imp}$ (§4.4).
- **Main metric = PI′** (protection index with the matched-impostor floor), plus success rate, M2 and prior-work metrics.
- **Dataset = CelebA-HQ at 256×256**, all 30k images. They are also ComGAN's training images (OSN-transmission dataset); this overlap is checked and accepted (§4.2).
- **Pairs:** δ is computed with one fixed shield target $t_{sh}$ (`target.png`); each source is evaluated on $t_{sh}$ (seen) + 5 **demographically matched** unseen targets (gender, age, ethnicity; different identity).
- **Shields:** DF-RAP (audited), plain PGD (reference), PGD-EOT (DF-RAP ablation: DiffJPEG instead of ComGAN; best-case defender).
- **Pixel ranges (DF-RAP's code):** source images, shields and swaps in **[-1, 1]**; SimSwap's **target** input in **[0, 1]**. Images are stored as 8-bit PNG between stages. All DF-RAP calls go through `src/dfrap_api.py`.

---

## 1. Motivation

One-shot face-swappers such as **SimSwap** need a single photo to transplant a person's identity onto any target face; social media is the obvious source of such photos. **Proactive defences** add an imperceptible adversarial perturbation (a "shield") to a photo before upload so that a face-swapper fed with it produces a broken or wrong-identity result. Platforms, however, re-encode uploads with lossy compression, which removes much of the high-frequency structure such perturbations rely on.

**DF-RAP** (Qu et al., TIFS 2024) optimises the shield *through* a learned model of real platform compression (**ComGAN**), and its paper reports strong protection of SimSwap, also after real platform transmission. A recent preprint reports that under compression its protection on SimSwap is barely better than plain PGD (ArcFace identity similarity ≈0.36 vs ≈0.37; EOLT, arXiv 2512.07228), with important caveats (§1.1). These works respond by building **stronger shields**.

### 1.1 Related work: what each paper does and doesn't show
| Paper | Status | What it shows | Caveats relevant to us |
|---|---|---|---|
| **EOLT** (arXiv 2512.07228, Dec 2025) | Preprint, **no public code** | Table 1 (FFHQ, compression column = jpeg + fft + precision averaged): no attack 0.498, PGD 0.366, DF-RAP 0.359, PGD-EOT 0.322, EOLT 0.236 (ArcFace ID sim to source, lower = better). Our PI reading (floor 0, e.g. (0.498 − 0.359) / 0.498): DF-RAP keeps ≈0.28 of the identity removal, EOLT ≈0.53. Appendix A.2: JPEG is "much harder to generalize to" | Scored **only with ArcFace** (optimistic judge); JPEG **not reported separately**, QFs not given; **150 PGD steps vs DF-RAP's 10**; swapper for Table 1 not named; target handling not described (target folded into $F(x)$), **no unseen-target test**. Action: email authors for code |
| **NullSwap** (ICCV 2025) | Peer-reviewed, no code found | Feed-forward cloaking network; on SimSwap ArcFace sim 0.217 vs DF-RAP 0.468 | **No compression evaluation**; related work / future work only |
| ID-Eraser (2026), Phantom (2026) | Preprints, no code found | Report beating DF-RAP (ID-Eraser 0.419 vs 0.549 on SimSwap) | Compression only on themselves |
| FaceShield (ICCV 2025) | Code: `kuai-lab/iccv25_faceshield` | Targets **diffusion-based** swappers; JPEG 90/75/50 | SimSwap only as side test → not a fit |

**Take-away for the report:** there is **no established state of the art** for compression-robust face-swap shields (each paper uses its own data, judge and transformations; DF-RAP's SimSwap similarity ranges 0.27–0.55 across papers). Suggested wording: *"Stronger shields have since been proposed (EOLT, NullSwap); EOLT reports stronger transformation robustness than DF-RAP on SimSwap, but there is no established state of the art. Auditing them is future work."* Our gap: per-QF JPEG curve, independent judges, unseen targets, and the purifier.

**Our angle (gap):** the complementary **attacker** view — can an adversary **remove** an existing compression-aware shield, using compression as a free first step and a learned purifier as the second? Purification of protective perturbations is studied for art/diffusion protections (IMPRESS; Hönig et al. 2025) but underexplored for compression-robust face-swap shields. If a cheap purifier re-enables the swap, users of such shields have a false sense of security.

> Wording note: claim "underexplored for compression-robust face-swap shields", **not** "first time" / "not explored".

---

## 2. Research questions

- **RQ1** — To what extent does realistic social-media (JPEG) compression degrade DF-RAP's protection against SimSwap face swapping, including on targets the shield was not optimised for?
- **RQ2** — Can a learned purifier remove the protection that survives compression, and at what cost to image quality?

RQ1 is a controlled measurement; RQ2 is the novel contribution. Both outcomes are informative (if the purifier fails, DF-RAP is more robust than defender-side results suggest). Target generalisation (seen vs unseen targets, §4.4b) is a **sub-analysis of RQ1**, not a separate RQ.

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

### 3.5 PGD-EOT (third shield, DF-RAP ablation)
- **EOT** (Expectation over Transformation, Athalye et al. 2018): maximise the loss *in expectation* over random transformations, $\max_\delta \mathbb{E}_{T}\big[\mathcal{L}(S(T(x+\delta),t))\big]$, estimated by sampling one (or a few) $T$ per PGD step.
- **Here:** $T$ = differentiable JPEG (`DiffJPEG`, already in DF_RAP) at a QF drawn from **the same distribution as ComGAN's PDJB**: `external/DF_RAP/data/qf.txt` (QF 71–100 with the measured platform frequencies; 100 = no JPEG). Same loss, ε = 0.05, step 0.01, **10 steps**, random start as DF-RAP → equal compute (`n_samples=1`).
- Interpretation: plain PGD ($T$ = identity) → DF-RAP ($T$ = ComGAN: learned U-Net + DiffJPEG) → PGD-EOT ($T$ = DiffJPEG only). With the **same QF distribution**, the DF-RAP vs PGD-EOT difference isolates what ComGAN's *learning* adds over plain JPEG maths. (A wider QF range, e.g. down to 50, would change two things at once: optional variant only, clearly labelled.)
- **Best-case defender caveat:** DiffJPEG uses standard JPEG tables, i.e. almost what we evaluate with (Pillow) → state it in the report. Note that neither shield optimises for $q < 71$, so the low end of our sweep is unseen by both.
- **Implemented** in `src/shields.py` (`pgd_eot`, `RandomDiffJPEG`; DiffJPEG and `qf.txt` reached via `dfrap_api`): copy the SimSwap branch of `LinfPGDAttack.perturb`, replace `self.ComG(X)` by `rand_jpeg(X)`; the swap must be differentiable — not `simswap_fake`, which runs under `no_grad`. Sample with torch (as ComGAN does) so `seed=` covers it:
```python
qf, freq = [[float(v) for v in l.split(",")] for l in open(DFRAP / "data" / "qf.txt")]   # line 1 QFs, line 2 freqs
_jpeg = {int(q): DiffJPEG(256, 256, differentiable=True, quality=int(q)).to(dev) for q in qf if q < 100}
def rand_jpeg(x):                       # x in [-1, 1]; DF_RAP's DiffJPEG takes [0, 1] and RETURNS [-1, 1]
    q = int(qf[torch.multinomial(torch.tensor(freq), 1).item()])
    return x if q == 100 else _jpeg[q]((x + 1) / 2)   # no rescale (decompression.py already maps to [-1, 1])
```
- Checks (done 2026-11-22): DiffJPEG output in [-1, 1]; PSNR at q=71 = 34.1 dB (Pillow: 33.3 dB); sampled QF histogram matches `qf.txt`; L∞ = ε; ≈2 s per shield on the GTX 1660 Ti.

### 3.6 Face verification thresholds (τ) — background
- A face recogniser maps a face to an embedding; two faces are declared "same person" if $\cos \ge \tau$.
- Cosine values are **not comparable across models**: genuine pairs (same person, different photos) rarely reach 1, impostor pairs (different people) rarely sit at 0, and where both clouds lie depends on the model. τ is the model's own decision point.
- **FAR** (false-accept rate) = fraction of impostor pairs with $\cos \ge \tau$. FAR = 1e-3 ⇒ τ = 99.9th percentile of impostor scores. **TAR** (genuine/true-accept rate) = fraction of genuine pairs with $\cos \ge \tau$ (sanity check).
- τ is set from **impostors only**; within-person variation (makeup, hair, lighting, pose, age) affects TAR, not τ. It is part of the genuine distribution by design (recognisers are trained to be invariant to it).
- **Demographically matched impostors** (same gender, age group, ethnicity) are the hard case (NIST FRVT: false matches are much more frequent within the same demographic) and match our threat model (failed swap ≈ similar-looking stranger). Use a high quantile, not the max (outliers: look-alikes, CelebA label noise).

---

## 4. Methods

```
Source x → shield x+δ → JPEG J_q → [Purifier P_φ (RQ2)] → SimSwap S(·,t) → FaceNet / AdaFace / ArcFace scoring
```

### 4.1 System under test
| Component | Details |
|---|---|
| SimSwap | 224 "people" checkpoint + `arcface_checkpoint.tar` |
| DF-RAP shield | released code + ComGAN checkpoint, defaults above, `faketype="simswap"`, `comgan=True` |
| Plain PGD reference | same attack, `comgan=False` — isolates what compression-awareness adds |
| PGD-EOT | PGD through DiffJPEG at a QF drawn from ComGAN's `qf.txt` distribution (§3.5); best-case defender |
| Shield target | δ computed **once per source** with fixed $t_{sh}$ = DF-RAP's `data/simswap_target/target.png`; evaluated on $t_{sh}$ (seen) **and 5 demographically matched targets** (unseen) — a real user doesn't know the attacker's target |

**Role of the target throughout the pipeline** (the target is never modified):
| Stage | Target's role |
|---|---|
| Shield generation | Fixed input inside the PGD loss ($t_{sh}$) → affects the exact δ |
| JPEG | None — only the source is compressed |
| Swapping | Provides pose, expression, background; different identity, demographically matched |
| Metrics | None directly — identity is compared with the source $x$ |
| Purifier | None — it only sees source images |

### 4.2 Data

| Dataset | What it is | Role in DF-RAP | Role in our project |
|---|---|---|---|
| **CelebA** (aligned) | 202,599 web-crawled celebrity faces, ≈10,177 identities, 178×218, stored as JPEG | Source of train and test images | Not used directly; provides identity labels (`identity_CelebA.txt`) and gender/age attributes (`list_attr_celeba.txt`) behind CelebA-HQ |
| **OSN-transmission mini CelebA** | The 30,000 CelebA-HQ images at 256×256 (verified, see below); 7,500 each uploaded/downloaded via Facebook, Twitter, WeChat, Weibo; (original, transmitted) pairs; each original went through **one** platform | **ComGAN's training data** | Not used: only for the one-off overlap check below (data deleted locally 2026-11-22; S2 dropped) |
| **CelebA-HQ** | 30,000 images selected from CelebA, re-cropped and enhanced (Karras et al. 2018), 1024×1024; we use the CelebAMask-HQ release (high-quality JPEG + mapping to CelebA) | Not used | **Our source and target images**, downscaled to 256×256 |

**Why CelebA-HQ**
- **(Near-)uncompressed starting point** — CelebA files are small 178×218 JPEGs, so a sweep would measure re-compression. The CelebAMask-HQ files are high-quality JPEGs at 1024², and the 4× downscale to 256 removes most block artefacts.
- **Identity labels** via the CelebA mapping — needed for identity-disjoint splits and τ calibration (see below).
- **Cleaner, tighter face crops**, closer to what SimSwap/ArcFace expect.

**Overlap with ComGAN's training set: checked 2026-11-14, accepted, no filtering.** The OSN-transmission "originals" *are* CelebA-HQ.
- 29,988 of the 30,000 CelebA-HQ images are in the OSN set, matched by CelebA file name through `CelebA-HQ-to-CelebA-mapping.txt`.
- Matched pairs have the same pixels: mean absolute difference ≈4/255 at 256², against 65–85 for unrelated faces.
- Removing the overlap (the original plan) would leave 12 images, so we keep all 30k.

Why this is acceptable (state it as a limitation in the report):
- ComGAN models *compression*, not faces: it learned what platforms do to an image. The shield δ itself is not learned; it is computed per image by PGD.
- Our evaluation compresses with real Pillow JPEG, never ComGAN (§4.3). SimSwap, FaceNet and ArcFace were not trained on the OSN set. (Our purifier does train on CelebA-HQ, but on identities disjoint from the test set, as planned.)
- Any residual effect (ComGAN approximating compression slightly better on images it was trained on) can only make DF-RAP's shield *stronger* on our images. That favours the defender, so it is conservative for our attacker-side claims, the same direction as §4.3.

Re-check it (prints 29988; needs the OSN set re-downloaded from github.com/ZOMIN28/OSN-transmission_mini_CelebA into `external/DF_RAP/data/`):
```bash
comm -12 <(awk 'NR>1{sub(/\.jpg$/,"",$3); print $3}' data/CelebAMask-HQ/CelebA-HQ-to-CelebA-mapping.txt | sort) \
         <(ls external/DF_RAP/data/OSN-transmission_mini_CelebA/original_images | sed 's/\.png$//' | sort) | wc -l
```

**Purifier (RQ2): no data leakage, but a distribution-shift caveat.** Leakage means information about test images
reaching training. The purifier's train and test sets are identity-disjoint within CelebA-HQ, so it never sees a test
image, and ComGAN having seen the images passes nothing about them to the purifier. However, the purifier learns to
undo δ, and δ is shaped by ComGAN's gradients. All our shields (purifier train *and* test) come from images ComGAN has
seen, while a real user's photo is unseen. This is consistent within the experiment, but transfer to unseen photos is
unknown, and for RQ2 so is the direction of any bias. Measured by supplementary check **S4** (§7).

**Why identity labels matter** (CelebA `identity_CelebA.txt` via the CelebAMask-HQ mapping):
| Use | Why |
|---|---|
| Test sources | One image per person (no person counted twice) |
| Targets | Must be a *different* person from the source (else the "swap" is trivially high) |
| τ calibration | Genuine pairs need two photos of the same person |
| Purifier splits | No person in both train and test (the purifier restores identity; FaceNet scores identity) |

(With a one-photo-per-person dataset the first and last come for free, but τ calibration still needs a labelled set.)

**Demographic labels and matched pairs** (`scripts/annotate_demographics.py` → `data/celebahq_256/_demographics.csv`)
- Gender = CelebA `Male`; age = CelebA `Young` (2 groups), from `data/celeba/Anno/list_attr_celeba.txt`. Ethnicity = **FairFace 4-class** classifier (White, Black, Asian, Indian), done 2026-11-22:
  - Weights (Google Drive links in the `joojs/fairface` README): `fairface_alldata_4race_20191111.pt` (SHA-256 `c6b3494e…5deef3`) for the labels, and the 7-class `res34_fair_align_multi_7_20190809.pt` (SHA-256 `37f2e74c…0fdb2c1`) for comparison only. Both are plain torchvision ResNet-34 state dicts with an **18-output** head (not 15).
  - Inference follows `predict.py` of `dchen236/FairFace` @ `74b4f93`: race = outputs `[:4]` (4-class model) / `[:7]` (7-class: White, Black, Latino_Hispanic, East Asian, Southeast Asian, Indian, Middle Eastern); 7-class model also gender `[7:9]` (Male, Female) and age `[9:18]`; one softmax per slice. Their dlib detection + `get_face_chips` (300 px, padding 0.25) is skipped: CelebA-HQ is already aligned (crops are looser than dlib's chips). Then resize 224, ImageNet normalisation. Runs in `dfrap`, no extra packages.
  - Per identity: `race4_id` = argmax of the mean race4 probabilities over that person's images (per-image labels disagree for 28 % of identities; per-image `race4` is kept too); `race7_id` likewise. `race4_ok = 0` flags a **conflict**: `race7_id` ∈ {White, Black, Indian, East/Southeast Asian→Asian} maps to another group, or race4 Asian vs race7 Latino_Hispanic / Middle Eastern. 388 / 6,217 identities conflict. Spot-check: the 4-class model puts many White people in Asian (≈ 15 % of race4-Asian identities had race7 White) and Indian.
  - **Matching uses `ethnicity`** (`src/demographics.load_demographics()`): `race4_id` where `race4_ok = 1`; every conflicted identity was inspected (`notebooks/02_demographic_labels.ipynb`) and resolved by rule: any conflict involving White (either model) → **White** (both models are most reliable on White faces); Asian / Black / Indian ∧ Latino_Hispanic → new group **Hispanic** (the 4-class model has no such class); Asian ∧ Indian → Indian; Indian ∧ East Asian → Indian; Black ∧ Indian → Black; Black ∧ Southeast Asian → Black; Black ∧ East Asian → White; Black ∧ Middle Eastern → White; White ∧ anything → White; Asian ∧ Black, Asian ∧ Middle Eastern, Indian ∧ Black, Indian ∧ Southeast Asian, Indian ∧ Middle Eastern → **dropped** (ambiguous). An unknown conflict raises an error. The raw CSV is never edited; the rules live in code.
  - **Caveats:** Hispanic collects the race7-Latino people whose race4 label is Asian, Black or Indian; those with race4 White (188 ids) stay White, so "Hispanic" covers only non-White-looking Hispanics. Labels mix model output and our visual judgement.
  - **Review status** is tracked per (race4_id, race7_id) cell in `demographics.REVIEWED` (notebook 02 shows it and by default pages only through unreviewed cells). 2026-11-22: all 23 non-agreeing cells reviewed (17 conflict cells, 388 ids, + race4 White/Black/Indian ∧ race7 Latino_Hispanic / Middle Eastern, 6 cells, 410 ids).
  - **Result (2026-11-22):** 30,000 images, 6,217 identities. FairFace gender = CelebA `Male` on 96.0 % of images (preprocessing sanity check). Final `ethnicity` for 6,183 identities (99.5 %; 34 dropped), 29,923 images: White 80.3 %, Black 7.9 %, Asian 6.3 %, Hispanic 3.4 %, Indian 2.1 % of identities. Smallest (gender, age, ethnicity) groups: female/not-young Indian 5 images (5 ids), Hispanic 18 (7), Asian 30 (14) → the (gender, age) fallback below will apply to some groups.
  - Other columns: per-image `race4_conf`, `p_*`, `race7`, `race7_conf`, `ff_male` (FairFace gender).
  - The CSV is **committed** (a `.gitignore` exception inside `data/`) and the FairFace weights were deleted after labelling: to regenerate, download them again (README → Demographic labels) and run the script.
- Report the resulting distribution in the data section (CelebA is reported to be skewed towards White faces — FairFace paper — so measure, don't assume).
- **Evaluation targets:** 5 per source, same (gender, age, ethnicity) group, different identity. If a group has < ~10 test-eligible images, fall back to (gender, age) matching for that group and note it.
- **Shield target $t_{sh}$ stays fixed** (not matched): matching is the attacker's choice, the defender doesn't know the target.
- Labels are predictions, used only to build pairs and calibrate τ; never reported per person. Per-group fairness analysis = future work.

**Splits** (all by identity)
- **Test:** 500 sources, one per identity, each with $t_{sh}$ + 5 matched targets. Fixed once in `configs/pairs.csv` — never regenerate.
- **Implemented** in `src/pairs.py` (2026-11-22), written once by notebook 03 to `configs/splits.csv` / `configs/pairs.csv`: 500 test / 300 validation / 5,383 train identities (random, not stratified; 2,278 / 1,230 / 26,415 photos). Gender and age per identity = majority vote over the person's photos (CelebA `Young` disagrees within 788 identities, `Male` within 164; tie → 1). Targets = one random photo each of 5 distinct other **test** identities, drawn uniformly over identities. Fallback to (gender, age) when the group has < 10 eligible test photos or < 5 identities: 23 / 500 sources.
- **Validation (RQ2):** a few hundred images, for λ tuning and checkpoint selection.
- **Purifier training (RQ2):** 10–20k CelebA-HQ images; also used for τ calibration. Identities **disjoint** from test and validation.

### 4.3 Compression
- Standard **JPEG via Pillow**, assumed representative of platform compression (the core lossy step). Real platforms may add resizing/transcoding, which generally removes *more* perturbation ⇒ our robustness estimates are likely **optimistic for the defender** (conservative for our attacker-side claims). See supplementary checks (§7).
- Sweep $q \in \{\text{none}, 95, 92, 90, 85, 80, 70, 50\}$; report $q=92$ ("Facebook-like") and $q=85$ ("Twitter-like") as named points (DF-RAP's platform measurements).
- `none` = 8-bit PNG round-trip only, so all conditions share the same pixel quantisation.
- Fix and record Pillow's `subsampling` parameter (and Pillow version — encoders differ).
- **ComGAN is never used for evaluation.**
- **Resizing is out of scope**, following DF-RAP ("we focus on … compression, considering that compression operations are more destructive and widespread"; their OSN mosaics were kept under platform resize thresholds, so ComGAN most likely did not learn resizing). Three resizings, don't confuse them: (1) our 1024→256 preprocessing happens *before* the shield → harmless; (2) SimSwap/ArcFace's internal resize (224 / 112) is inside the PGD loop → already accounted for; (3) **platform downscaling after upload** = the concern. A lone 256² face is below every platform's resize threshold; real photos (~4000×3000) get downscaled 2–3× → low-pass → likely removes *more* protection. Report wording: *"Following DF-RAP's scope, we model compression only. Platforms additionally downscale large photos; since downscaling is a low-pass operation, real-world protection is likely lower than our estimates."* Optional test: S1 (§7).

### 4.4 Metrics
Notation for a pair $(x,t)$ at quality $q$: $sw_{cl} = S(J_q(x), t)$ (unprotected), $sw_{sh} = S(J_q(x+\delta), t)$ (protected). $J$ = a judge's L2-normalised embedding; cos = cosine similarity.

**Judges** (measuring instruments, not the object of study):
| Judge | Model | Role | Notes |
|---|---|---|---|
| **FN** FaceNet | InceptionResNet-V1, VGGFace2 (`facenet-pytorch`) | **Main**, independent, older | resize 160×160; standardisation $(x-127.5)/128$ ≈ [-1,1] = DF-RAP range — verify |
| **ADA** AdaFace | IR-101, WebFace4M/12M (`mk-minchul/AdaFace`) | Second independent, modern | **112×112 aligned, BGR**, own normalisation. **Gate:** genuine ≫ impostor on clean CelebA-HQ (our crops are only resized, not aligned its way) before any AdaFace number is used; same check for FaceNet. Don't use InsightFace `buffalo_l` (ArcFace-trained, not independent) |
| **AF** ArcFace | SimSwap's own checkpoint | **Optimistic** (the attacked network) | same weights as inside SimSwap |

| Metric | Definition | Question answered |
|---|---|---|
| **M1 Identity transfer** | $s_{cl} = \cos(J(sw_{cl}), J(x))$; $s_{sh} = \cos(J(sw_{sh}), J(x))$ | Does the swap look like the source person? $s_{cl}$ = achievable ceiling at this $q$ |
| **PI′ Protection index** (main) | $\mathrm{PI}'(q) = (\bar s_{cl} - \bar s_{sh}) / (\bar s_{cl} - \bar s_{imp})$, ratio of means over pairs; $\bar s_{imp}$ = matched-impostor mean of that judge | Fraction of achievable identity transfer removed by the shield. ≈1 = swap looks like a similar stranger, ≈0 = broken. (Old PI = special case $\bar s_{imp}=0$; report it too for continuity) |
| **Success rate** (headline) | fraction of pairs with $s_{sh} < \tau_J$; **also report the clean-swap rate** (fraction with $s_{cl} \ge \tau_J$) | Would face verification reject the protected swap? Clean-swap pass rate = ceiling (if clean swaps rarely pass, use PI′) |
| **Stopped rate** (added 2026-12-12) | $(\text{clean pass} - \text{shield pass}) / \text{clean pass}$ per cell, pass = $s \ge \tau_J$ (`metrics.stopped_table`, same paired source bootstrap) | Of the swaps that would pass verification unprotected, what share does the shield stop? = PI′ on the pass/fail outcome (floor 0); not inflated by clean swaps that fail anyway. **τ breaking point** = mildest q with stopped < 0.1, reported next to the PI′ one |
| **M2 Shield effect** | $d = \cos(J(sw_{sh}), J(sw_{cl}))$; report $1 - \bar d(q)$ | Did the shield change the swap's identity vs the attacker's intended output **at the same q**? Compression-normalised by construction |
| **Judge gap** | $\mathrm{PI}'_{AF} - \mathrm{PI}'_{FN}$ (and vs ADA) | Protection specific to the attacked network vs visible to independent recognisers |
| **Prior-work metrics** | mean L1 $\|sw_{sh} - sw_{cl}\|_1$; DF-RAP's SimSwap defence success rate (ArcFace similarity < 0.4) | Comparability with the DF-RAP paper (§IV-A) |
| **Visibility / fidelity** | PSNR, SSIM, LPIPS: $x$ vs $x+\delta$; $x$ vs purifier output | Shield invisible? Purification preserves image? |

- Always compare against $J$ of the **clean original** $x$ (the impersonated person).
- Bootstrap 95 % CIs (resample **sources**, 1,000×: the 6 pairs of a source share its δ, so pairs are not independent; `metrics.bootstrap_cell_means`). Fix all $\tau_J$, $\bar s_{imp,J}$ and the PI′ "broken" threshold (0.1) **before** running experiments.

**τ calibration procedure** (`src/calibration.py`, run by notebook 03 → `configs/tau.json`), once, on **clean** images of **training identities** (test set untouched), per judge:
```python
emb = {img: J(img) for img in calib_images}          # embed each image once
gen = cos over genuine pairs   (same identity, different photos)
imp = cos over impostor pairs  (different identities, SAME gender/age/ethnicity group)  # ≥ ~1e5 pairs
tau   = np.quantile(imp, 0.999)                       # FAR = 1e-3
s_imp = imp.mean()                                    # PI′ floor
tar   = (gen >= tau).mean()                           # report: TAR @ FAR=1e-3
```
- One **pooled** τ per judge (matched impostors drawn across all groups); per-group τ = fairness analysis, out of scope.
- **Sensitivity check:** also compute τ from random (unmatched) impostors and report both; conclusions should hold under either.
- Don't stratify genuine pairs by makeup / hair / pose — not needed. Optional robustness plot: clean-swap similarity vs source–target head-pose difference.

### 4.4b Target generalisation (sub-analysis of RQ1)
Why: δ is optimised against $t_{sh}$; PGD may exploit features specific to that target's rendering (pose, face shape, skin tone, lighting) → protection may be strongest on $t_{sh}$ and weaker on dissimilar targets. Most of the effect should go through the corrupted ArcFace identity vector (target-independent), but this is not guaranteed. Prior work doesn't test it (EOLT does not describe target handling; check DF-RAP §IV-A before claiming the same for DF-RAP).
1. **Seen vs unseen:** PI′ and success rate on $t_{sh}$ vs the 5 unseen targets.
2. **Dose-response:** per unseen target, similarity to $t_{sh}$ (FN/ADA/AF cosine between the two target images, or shared gender/ethnicity) → plot PI′ vs similarity.
3. **Confound:** $t_{sh}$ is fixed while evaluation targets are matched to the source → for some demographic groups targets differ systematically from $t_{sh}$. When comparing groups, compare at similar similarity-to-$t_{sh}$ (or include it as a covariate).
- Don't fix it (multi-target shields = averaging the loss over several targets per PGD step = defender-side improvement, future work).

### 4.5 Full pipeline (pseudocode)

```text
# ── 0. Setup (once) ─────────────────────────────────────────────────────
labels = CelebA {identity, Male, Young} + FairFace ethnicity        # _demographics.csv
test_src, val_src, train_src = split_by_identity(CelebA_HQ_256)    # all 30k (overlap accepted)
pairs = for x in test_src: (x, t_sh) + 5 (x, t), t matched to x, other identity  # pairs.csv
for J in [FN, ADA, AF]:                                            # clean train identities
    tau[J]   = quantile(matched_impostor_sims[J], 0.999)          # FAR = 1e-3
    s_imp[J] = mean(matched_impostor_sims[J]);  log TAR(genuine_sims[J] >= tau[J])
Q = [none, 95, 92, 90, 85, 80, 70, 50]

# ── 1. Shields (once per source; nets frozen, only δ is optimised) ─────
for x in test_src:
    x_adv[x] = png8(x + DF-RAP(x, t_sh))        # PGD through ComGAN → SimSwap
    x_pgd[x] = png8(x + PGD(x, t_sh))           # reference without ComGAN
    x_eot[x] = png8(x + PGD_EOT(x, t_sh))       # DF-RAP ablation (§3.5)
    log visibility: PSNR/SSIM/LPIPS vs x

# ── 2. RQ1: compression sweep ─────────────────────────────────────────
for (x, t) in pairs:
  e_x = {J: J(x) for J in [FN, ADA, AF]}         # reference: clean original
  for q in Q:
    sw_cl = S(J_q(x), t)                         # C0 (q=none) / C1
    for shield in [x_adv, x_pgd, x_eot]:
      sw_sh = S(J_q(shield[x]), t)               # C2 (q=none) / C3
      for J in [FN, ADA, AF]:
        s_cl = cos(J(sw_cl), e_x[J])             # M1 ceiling
        s_sh = cos(J(sw_sh), e_x[J])             # M1 attacker success
        d    = cos(J(sw_sh), J(sw_cl))           # M2 shield effect
      l1 = |sw_sh − sw_cl|₁                      # prior-work metric
      log row(pair, t, seen=(t == t_sh), sim_t_tsh, shield, q, judge, s_cl, s_sh, d, l1)

aggregate per (shield, q, judge, seen/unseen): PI′, success (shield + clean), 1 − d̄, L1, CIs
→ RQ1:   PI′(q) and success(q) curves; breaking point = highest q with PI′ < 0.1 (and with stopped rate < 0.1)
→ RQ1b:  seen vs unseen targets; PI′ vs sim(t, t_sh)                (§4.4b)
→ Check: DF-RAP at q=none protects on t_sh: PI′ 95 % CI above 0 (FN and AF)

# ── 3. RQ2: purifier training (train_src; checkpoint chosen on val_src) ─
for x in train_src:  store (x, png8(x + DF-RAP(x, t_sh)))         # setup A
train residual U-Net P_φ (P(x̃) = x̃ − r_φ(x̃)):
    q ~ Q;  x̃ = J_q(x_adv)   (p ≈ 0.2: x̃ = J_q(x), so clean inputs stay intact)
    L = λ1·|P(x̃) − x|₁ + λ2·LPIPS(P(x̃), x) + λ3·(1 − cos(AF(P(x̃)), AF(x)))

# ── 4. RQ2: evaluation on test pairs ──────────────────────────────────
B = [P_φ, extra JPEG, Gaussian blur, median, FBCNN, DiffPure]
for (x, t) in pairs:
  for q in Q:
    sw_cl = S(J_q(x), t)
    for shield in [x_adv, x_pgd, x_eot]:         # x_pgd, x_eot unseen in training → C7
      for b in B:
        sw_pu = S(b(J_q(shield[x])), t)          # C4 (P_φ) / C5 (baselines)
        log s_pu, d_pu per judge; fidelity PSNR/SSIM/LPIPS(b(J_q(shield[x])), x)
    sanity: S(P_φ(J_q(x)), t) vs sw_cl           # C6: clean images unharmed
→ RQ2: PI′ / success vs q for compressed (C3) vs compressed + purified (C4);
       P_φ vs baselines at q = 92, 85; transfer to unseen shields; fidelity cost; grid
```

### 4.6 Conditions
| ID | Source fed to SimSwap | Purpose |
|---|---|---|
| C0 | $x$ | Upper bound of identity transfer |
| C1 | $J_q(x)$ | Control: compression alone; reference for PI′ and M2 |
| C2 | $x+\delta$ | Shield without compression; reproduction check |
| C3 | $J_q(x+\delta)$ | **RQ1** — passive degradation (DF-RAP, plain PGD, PGD-EOT), seen vs unseen targets |
| C4 | $P_\phi(J_q(x+\delta))$ | **RQ2** — active removal |
| C5 | $b(J_q(x+\delta))$, $b$ ∈ baselines | Is a learned purifier needed? |
| C6 | $P_\phi(J_q(x))$ | Sanity: purifier doesn't damage clean images |
| C7 | $P_\phi(J_q(x+\delta'))$, $\delta'$ ∈ {PGD, PGD-EOT} | Generalisation to shields unseen in training |

### 4.7 Purifier (RQ2)
**Threat model.** DF-RAP is public, so the attacker shields **their own** face images (any public dataset) to obtain (shielded, clean) training pairs. The victim's clean original is **never** available: at inference the purifier sees only $J_q(x+\delta)$ scraped from social media. Standard supervised denoising (add noise to clean images yourself, apply to noisy images whose clean version you never had). White-box access to the shield *algorithm*, not to the victim's photo. The identity-disjoint split simulates this.

**Architecture.** U-Net at 256×256: 4 down levels (≈64→128→256→512 channels), bottleneck, 4 up levels with skip connections; **residual** output $P(\tilde x) = \tilde x - r_\phi(\tilde x)$; no QF input (blind).

**Training data.**
- Generate shields **once** on training identities, save as 8-bit PNG next to the clean $x$ (expensive: 10 PGD steps through SimSwap per image → time 100 images first, then batch).
- **Compress on the fly** in the data loader (random $q$ from the sweep, Pillow) → new compression each epoch, no storage cost. No gradient through JPEG needed.
- With probability $p \approx 0.2$ feed a clean $J_q(x)$ (purifier must leave unprotected images alone, checked by C6).

**Loss.** $\lambda_1 |P(\tilde x)-x|_1 + \lambda_2\,\mathrm{LPIPS}(P(\tilde x),x) + \lambda_3 (1-\cos(\mathrm{AF}(P(\tilde x)),\mathrm{AF}(x)))$; start λ₁=1, λ₂=0.5, λ₃∈[0.1, 0.5], tune on validation (final: λ₃ = 0.25, not tuned; 2026-12-13, §12). The ArcFace term targets the channel SimSwap reads; it doesn't require pixel-perfect restoration, only identity, which may help generalisation. **Evaluation uses FN and ADA**, never only AF. Checkpoint chosen by PI′ on **validation** (FN), never test.

**Shields (setups).** "Training on an attack" = which shield generated the training data; same identity split for all.
| Setup | Train on | Test on | Tells you | Status |
|---|---|---|---|---|
| **A** | DF-RAP | DF-RAP, PGD, PGD-EOT | Can an attacker who knows DF-RAP remove it? Transfer to other shields (C7) | **Main** (1 training run) |
| **B** | DF-RAP + PGD + PGD-EOT | each | One purifier for all shields (realistic: attacker doesn't know which shield) | Stretch |
| **C** | two of three | the third | Generalisation to an unknown shield | Future work |

Generalisation is genuinely open: all shields are L∞ PGD with ε = 0.05 against the same SimSwap/ArcFace (shared structure; purifier may learn a generic "back to a natural face" mapping like DiffPure), but frequency content differs (plain PGD mostly high-frequency; DF-RAP / PGD-EOT pushed into JPEG-surviving lower frequencies).

**Baselines:** extra JPEG, Gaussian/median blur, **FBCNN** (pretrained JPEG-artefact removal; `fbcnn_color.pth`), **DiffPure** (noise partway, denoise with a pretrained diffusion model; slow → subset). FBCNN and DiffPure dropped 2026-12-13 (§12): only extra JPEG (q = 75), Gaussian blur (radius 1) and 3×3 median were run.

---

## 5. Plan
| Phase | Work | Exit criterion |
|---|---|---|
| 1 | Demographic labels (FairFace + CelebA); `pairs.csv` with matched targets; AdaFace judge; τ / $\bar s_{imp}$ calibration for FN, ADA, AF; metrics (PI′, success, bootstrap); run C0–C2 at scale | C2 on $t_{sh}$ without compression: PI′ 95 % CI above 0 for FN and AF (the shield measurably protects) |
| 2 | JPEG sweep (C1, C3) for DF-RAP, plain PGD and PGD-EOT; three judges; seen vs unseen targets | PI′ / success-vs-q curves with CIs (RQ1, RQ1b) |
| 3 | Generate purifier training data; train U-Net (setup A); baselines; C4–C7 | Purifier vs baselines comparison (RQ2) |
| S | Stretch: purifier setup B; supplementary checks (§7: S1 downscale→JPEG, S2–S3 real platforms, S4 FFHQ) | As time allows |

Priority is fixed: RQ1 (DF-RAP, plain PGD, PGD-EOT) → RQ2 (purifier) → further shields/datasets only if time remains.

---

## 6. Open questions for the supervisor
1. Shield target protocol: δ once per source with fixed $t_{sh}$ and evaluated on unseen targets (current choice), or per (source, target) pair as a best case?
2. Is a purifier trained with white-box access to DF-RAP an acceptable threat model, or should the main result be on an unseen shield?
3. Is PGD-EOT a sufficient stronger defender, given that EOLT and NullSwap have no public code?
4. Requirements for reporting an attack on a privacy protection (e.g. not releasing purifier weights)?
5. Is it acceptable to keep the overlap with ComGAN's training set (§4.2)? OSN set = CelebA-HQ, so there is no clean alternative within CelebA-HQ.

## 6b. Limitations (for the report)
- Test images overlap ComGAN's training set (accepted, §4.2); shields may behave differently on photos ComGAN never saw (S4).
- Compression = JPEG only; platform resizing/transcoding not modelled → protection likely overstated (§4.3).
- One fixed shield target (as in DF-RAP's code); multi-target shields out of scope (§4.4b).
- Demographic attributes are classifier predictions, used only for pairing/calibration; CelebA-HQ is skewed → small groups.
- Purifier assumes white-box access to the shield algorithm (not to the victim's photo).
- EOLT / NullSwap not audited (no public code).

---

## 7. Supplementary material (only if time allows)

**Why:** real platforms are more than JPEG — possible resizing (low-pass), custom quantisation tables, double compression, transcoding (HEIF/WebP), and size-dependent behaviour (small images may be left untouched; DF-RAP stitched faces into mosaics before uploading). Note: DF-RAP's DAC argument is about *learned* pixel-matching approximators failing to destroy perturbations, not about JPEG itself — real JPEG quantisation is the dominant destructive step, which is why ComGAN embeds a JPEG block.

| Check | How | Cost |
|---|---|---|
| **S1 More realistic simulation** | "Downscale → JPEG": downscale the shielded image by $r \in \{0.75, 0.5\}$ (any standard resampler — the factor matters, not the platform), JPEG at $q$ = 92 and 85 only, rescale to 256 before SimSwap (as the attacker would when re-cropping). 4 extra conditions, one resize call. (4:2:0 subsampling is already fixed) | Low |
| ~~**S2 How much of OSN does JPEG explain?**~~ **Dropped 2026-11-22** (OSN data deleted) | On the OSN-transmission (original, transmitted) pairs, per platform find the $q$ minimising the error between $J_q(\text{orig})$ and the transmitted image; report fitted $q$ and residual error | Low (no uploads) |
| **S3 Real-upload validation** | Upload ~100 shielded images (stitched into mosaics) to 1–2 platforms, download, crop back; compare PI(real) with PI(JPEG at fitted $q$) | Medium (manual) |
| **S4 Seen vs unseen by ComGAN (FFHQ)** | Repeat C2/C3 (shield alone) and C4 (purifier trained on CelebA-HQ only) on ~500–2k **FFHQ** images at 256 (70k Flickr faces, 1024² PNG, Karras alignment, more diverse, **no identity/attribute labels**, never seen by ComGAN; also used by EOLT and in DF-RAP's own test set). Gap in PI′(q) / success rate vs CelebA-HQ = effect of ComGAN having seen our images + generalisation of the purifier to a new face distribution; also gives comparability with EOLT. Evaluation only, no retraining; τ from CelebA-HQ; demographics via FairFace; random split ≈ identity-disjoint (mostly one image per person). Use a downscaled 256 mirror (full 1024 set ≈ 90 GB). Fallback: plain CelebA images not in CelebA-HQ (quality and crop differ too) | Low–medium (download + rerun) |
| **S5 PGD-EOT reproduction of EOLT's ranking** | Compare PGD-EOT's PI′ vs DF-RAP under JPEG (§3.5): independently checks EOLT Table 1's ranking (PGD-EOT > DF-RAP under compression) | Free: data already in the RQ1 run |

Report wording if not done: *"We model platform compression as standard JPEG over a quality-factor sweep, the core lossy step of social-media pipelines. Real platforms may add resizing or transcoding, which generally removes further perturbation; our estimates of shield robustness are therefore likely optimistic for the defender."*

---

## 8. Engineering notes (setup, environment, code facts)

### 8.1 Environment
- Conda env **`dfrap`**: Python **3.8**, DF-RAP's pinned stack (`torch==1.10.2+cu113`, `torchvision==0.11.3+cu113`, `torchaudio==0.10.2+cu113`, `numpy==1.19.5`, `matplotlib==3.3.4`, `opencv-python==4.5.5.64`, `Pillow==8.4.0`, `tqdm==4.58.0`) plus ours, all pinned in `requirements.txt` (which includes the PyTorch cu113 index): `facenet-pytorch==2.5.3`, `lpips==0.1.4`, `scikit-image==0.19.3`, `scipy==1.7.3`, `pandas==1.3.5`, `ipykernel==6.29.5`.
- AdaFace and FairFace add **no packages**: AdaFace's `requirements.txt` (Lightning, mxnet, bcolz, menpo…) is for training/benchmarks, we only use its `net.py` (torch only) with a tensor-only checkpoint; FairFace needs only torch/torchvision/Pillow/pandas (dlib skipped).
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
│   ├── setup_dfrap.sh        # clone DF_RAP + AdaFace into external/ at pinned commits, extract zips, verify weights (SHA-256), check data
│   ├── prepare_celebahq.py   # CelebA-HQ 1024 → 256 PNG + _index.csv (CelebA file, identity)
│   ├── annotate_demographics.py  # (Phase 1) FairFace 4-class + CelebA Male/Young → _demographics.csv
│   └── smoke_test.py         # SimSwap half of DF-RAP's demo through dfrap_api (GPU or CPU)
│   └── make_report_figs.py   # report figures (report/figs/*.pdf) + table rows (report/tables/*.tex) from results/rq1, prints every number quoted in the text
├── report/                 # final report (LaTeX, also on Overleaf): main.tex, references.bib, figs/, tables/ (generated)
├── docs/proposal/            # proposal.html (source) + proposal.pdf: short version of this file for the supervisor
├── notebooks/
│   ├── 01_baseline_visual.ipynb  # C0–C3, 3 shields × 3 judges, 3 sources × 4 targets × 8 q: swap grids, PI′, success, M2 (sanity, not stats)
│   ├── 02_demographic_labels.ipynb  # FairFace conflicts (race4_ok = 0): inspect per person, rules applied, final ethnicity / group sizes
│   └── 03_RQ1.ipynb          # RQ1 full run: §0 why calibrate (same pairs, 3 judges), splits + matched pairs, τ calibration, shields, JPEG sweep, PI′ / success / M2 with CIs, RQ1b
├── src/
│   ├── dfrap_api.py          # ONLY file importing DF-RAP code (absolute paths, CPU/GPU SimSwap loader)
│   ├── compression.py        # JPEG (Pillow, 4:2:0), png8 round-trip — done
│   ├── metrics.py            # FaceNet/AdaFace/ArcFace embedders, cos, PSNR, PI′, success rate, stopped rate, source bootstrap, breaking point — done
│   ├── demographics.py       # final ethnicity per identity: race4_id + manual rules for 4- vs 7-class conflicts — done
│   ├── shields.py            # PGD-EOT (DiffJPEG at qf.txt QFs in the PGD loop), via dfrap_api — done
│   ├── configs.py            # write-once CSV / JSON configs (read after the first write) — done
│   ├── pairs.py              # identity labels, splits, matched (source, target) pairs + invariant checks — done
│   ├── calibration.py        # judge embeddings of training photos, genuine / matched / random impostor scores, τ — done
│   ├── rq1.py                # resumable loops: shields → PNG, swaps → per-row CSV; shield visibility — done
│   └── purifier/             # (Phase 3) U-Net + training
├── configs/  splits.csv, pairs.csv, tau.json (τ, s_imp per judge), rq1.json (QFs, ε, FAR, PI′ threshold, seed) — written once by notebook 03, COMMITTED
├── results/                  # CSVs (commit): rq1/swap_scores.csv = one row per (pair, condition, q)
│                             # data/rq1/ (ignored): shields as PNG, calibration embedding cache
├── external/                 # gitignored: upstream repos at pinned commits, each keeps its .git, never edited
│   ├── DF_RAP/               # at 14eb38f (+ its weights; the OSN dataset is not needed)
│   └── AdaFace/              # at c60eaa7 (judge; metrics.py loads its net.py) + pretrained/*.ckpt
└── data/                     # gitignored: CelebAMask-HQ/, celeba/Anno/, celebahq_256/ — except celebahq_256/_demographics.csv (committed)
```
- Never commit data, weights or generated images (size; CelebA licence); one exception: `data/celebahq_256/_demographics.csv` (FairFace labels, weights deleted). Commit `pairs.csv`, configs, result CSVs, final figures.
- **DF_RAP is used as released — never edited, no patches.** Our code wraps it from `src/dfrap_api.py`. `setup_dfrap.sh` warns if DF_RAP's code has local edits, and writes DF_RAP's `.git/info/exclude` so that its own `git status` (and VS Code's nested-repo view) ignores our downloads.

### 8.3 Weights & checkpoints (manual downloads, see README)
| File | Where it goes | Source |
|---|---|---|
| `checkpoints.zip` → `ComGAN/ComG_model.pt` (dict with `ComG`, `ComG_woj`) | `external/DF_RAP/checkpoints/` (zip left as is; the script extracts it) | DF-RAP README, Google Drive |
| SimSwap 224 generator `latest_net_G.pth` (+ D1, D2, opt.txt) | `external/DF_RAP/SimSwap/checkpoints/people/` | DF-RAP's Drive folder "SimSwap (old)" |
| `arcface_checkpoint.tar` (a torch file — do NOT extract) | `external/DF_RAP/SimSwap/arcface_model/` | DF-RAP's Drive folder "SimSwap (old)" |
| PertG / StarGAN | — | **not needed** (StarGAN-only) |

`setup_dfrap.sh` verifies `ComG_model.pt`, `latest_net_G.pth` and `arcface_checkpoint.tar` by SHA-256. We use DF-RAP's Drive copies, **not** the SimSwap GitHub release 1.0: the Drive ArcFace is the dict format DF-RAP's code expects (`{'model': DataParallel(ResNet)}`, classes in `models.models`), so no alias module or format handling is needed.

### 8.4 Known code facts (verified on the `dfrap` env)
- **Hard-coded CUDA** in SimSwap's `fsModel` (`cuda:0`, `.cuda()`): bypassed by `dfrap_api.SimSwap`, which builds the same generator + ArcFace on any device; its swaps are identical to `deepfakes.simswap_model` (max diff 0.0). Everything else in DF_RAP already falls back to CPU. CPU: ≈30 s per shield (16 threads) vs ≈4–20 s on a GTX 1660 Ti.
- **Device is fixed at import** by DF_RAP's module globals (`attack.py`, `net/ComGAN.py`: cuda if available) → `dfrap_api.DEVICE` follows it; to force CPU, hide the GPU (`CUDA_VISIBLE_DEVICES=""`).
- **`weights_only`:** not used anywhere (torch 1.10 raises `TypeError` on it).
- **DiffJPEG ranges:** DF_RAP's `DiffJPEG` takes [0, 1] but returns **[-1, 1]** (`DiffJPEG/modules/decompression.py`). So ComGAN's output is [-1, 1] with or without its JPEG block (consistent), and wrappers must not rescale it again. `data/qf.txt`: line 1 = QFs, line 2 = frequencies.
- **Relative paths** are only used at load time (SimSwap options, `data/qf.txt` read in `ComGenerator.__init__`, already in the pickle) → `dfrap_api` uses absolute paths and never `chdir`s.
- **Seeding:** PGD's random start uses `np.random` (the demo only seeds torch) and ComGAN's QF sampling uses `torch.multinomial` → seed both (`dfrap_api.shield(..., seed=)`). Even seeded, GPU runs differ slightly (cuDNN non-determinism) → generate shields once, save as PNG, reuse.
- `demo.ipynb` writes its shields into `external/DF_RAP/data/images/adv/`, overwriting the shipped examples.
- `SimSwap/models/base_model.py` has a Python-2 `from sets import Set` in a fallback branch; only triggers if checkpoint weights mismatch (= wrong checkpoint).
- `sys.path` must include `external/DF_RAP` and `external/DF_RAP/SimSwap` (pickled ArcFace needs `models.*` importable) — done by `dfrap_api`.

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

### 8.5b Third-party models for evaluation and labelling
| Model | Source | Use | Env / notes |
|---|---|---|---|
| FairFace ResNet-34 (4-class; 7-class for comparison) | `joojs/fairface` README Drive links: `fairface_alldata_4race_20191111.pt`, `res34_fair_align_multi_7_20190809.pt`; code `dchen236/FairFace` @ 74b4f93 (not cloned) | Ethnicity labels → `_demographics.csv` | `dfrap` env; ResNet-34, 18-output head for both models; race = `[:4]` / `[:7]`, 7-class gender `[7:9]`, age `[9:18]` (verified vs `predict.py`); no dlib. Weights deleted after labelling (SHA-256 in §4.2) |
| AdaFace IR-101 | `mk-minchul/AdaFace` at c60eaa7 in `external/AdaFace` (cloned by `setup_dfrap.sh`); weights `adaface_ir101_webface12m.ckpt` (1.5 GB, Drive, SHA-256 checked) | Second independent judge | `dfrap` env; only its `net.py` (plain torch, loaded as `adaface_net`: DF_RAP owns the name `net`). Checkpoint holds only tensors (no Lightning needed); backbone cached as `*_backbone.pt`. Input = our [-1, 1] flipped to **BGR**, resized to 112 (no alignment). Gate passed (150 ids): d′ 4.2, AUC 0.98 (FaceNet: 3.9, 0.98); a 0.8 centre crop only adds d′ +0.4, so plain resize is kept |
| FaceNet | `facenet-pytorch==2.5.3` (pinned) | Second independent judge (main until 2026-12-12) | `dfrap` env; never upgrade (2.6+ needs torch 2.2) |
| FBCNN | `jiaxi-jiang/FBCNN`, `fbcnn_color.pth` (288 MB) | Purifier baseline | Phase 3 |
| DiffPure | `NVlabs/DiffPure` | Purifier baseline | Phase 3; slow → subset |

### 8.6 Conventions
- Save every intermediate image as **8-bit PNG** (shielded, purified) before the next stage; "q = none" = PNG round-trip.
- JPEG: Pillow `img.save(buf, "JPEG", quality=q, subsampling=<fixed>)`, reload, convert back to [-1,1].
- Log one CSV row per (pair, target, shield, q, judge[, purifier]); compute aggregates from the CSV, not inside the loop.
- Seeds fixed; QF list, ε and the PI′ threshold in `configs/rq1.json`; τ and $\bar s_{imp}$ per judge in `configs/tau.json` (JSON: PyYAML is not in the env).
- **One conda env (`dfrap`)** for everything, including FairFace and AdaFace.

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
| PI | Protection index, $(\bar s_{cl}-\bar s_{sh})/\bar s_{cl}$ (floor 0) |
| PI′ | Protection index with impostor floor, $(\bar s_{cl}-\bar s_{sh})/(\bar s_{cl}-\bar s_{imp})$ — **main metric** |
| τ | Face-verification threshold of a judge: "same person" if cos ≥ τ |
| FAR | False-accept rate: fraction of impostor pairs with cos ≥ τ (we use 10⁻³) |
| TAR | Genuine/true-accept rate: fraction of genuine pairs with cos ≥ τ |
| Genuine pair | Two different photos of the same person |
| Impostor pair | Two photos of different people (we use demographically matched ones) |
| $t_{sh}$ | Shield target: the fixed target δ is optimised against (`target.png`); "seen" target |
| Judge | Face recogniser used only for evaluation (FaceNet, AdaFace, ArcFace) |

---

## 10. References
1. Qu, Xi, Lu, Luo, Wang, Li. *DF-RAP: A Robust Adversarial Perturbation for Defending against Deepfakes in Real-world Social Network Scenarios.* IEEE TIFS 19, 2024. Code: github.com/ZOMIN28/DF_RAP · Data: github.com/ZOMIN28/OSN-transmission_mini_CelebA
2. *Towards Robust Protective Perturbation against DeepFake Face Swapping* (EOLT). arXiv:2512.07228, 2025.
3. Chen, Chen, Ni, Ge. *SimSwap.* ACM MM 2020. Code: github.com/neuralchen/SimSwap
4. Deng et al. *ArcFace.* CVPR 2019 · Schroff et al. *FaceNet.* CVPR 2015 (`facenet-pytorch`: github.com/timesler/facenet-pytorch)
5. Madry et al. *PGD.* ICLR 2018 · Kurakin et al. *I-FGSM* (Adversarial examples in the physical world), 2017 · Athalye et al. *EOT.* ICML 2018
6. Hönig, Rando, Carlini, Tramèr. *Adversarial Perturbations Cannot Reliably Protect Artists from Generative AI.* ICLR 2025 · Cao et al. *IMPRESS.* NeurIPS 2023
7. Ronneberger et al. *U-Net.* MICCAI 2015 · Zhang et al. *LPIPS.* CVPR 2018
8. Jiang, Zhang, Timofte. *FBCNN.* ICCV 2021 · Nie et al. *DiffPure.* ICML 2022
9. Liu et al. *CelebA.* ICCV 2015 · Karras et al. *Progressive GANs* (CelebA-HQ). ICLR 2018 · Lee et al. *MaskGAN* (CelebAMask-HQ mapping). CVPR 2020
10. Wang et al. *NullSwap: Proactive Identity Cloaking Against Deepfake Face Swapping.* ICCV 2025 (arXiv 2503.18678)
11. Jeong et al. *FaceShield: Defending Facial Image against Deepfake Threats.* ICCV 2025 (code: github.com/kuai-lab/iccv25_faceshield) · *ID-Eraser* (arXiv 2604.21465) · *Phantom* (arXiv 2606.31703)
12. Kim, Jain, Liu. *AdaFace: Quality Adaptive Margin for Face Recognition.* CVPR 2022 (code: github.com/mk-minchul/AdaFace)
13. Kärkkäinen, Joo. *FairFace: Face Attribute Dataset for Balanced Race, Gender, and Age.* WACV 2021 (code: github.com/dchen236/FairFace)
14. Karras, Laine, Aila. *A Style-Based Generator Architecture for GANs* (StyleGAN, FFHQ). CVPR 2019

> Bibliographic details partly written from memory — verify against Google Scholar / DBLP before the final report.

---

## 11. Status
| Item | State |
|---|---|
| Proposal v3.2 | Done (2026-11-20): `docs/proposal/proposal.html` + `proposal.pdf` (short version of this file) |
| `dfrap` conda env | Done; GPU verified (GTX 1660 Ti, torch 1.10.2+cu113) |
| Setup script (`setup_dfrap.sh`) | Done; weights verified by SHA-256 (OSN dataset step removed 2026-11-22) |
| Compat patch | Dropped — DF_RAP runs unmodified; CPU support via `src/dfrap_api.py` |
| `src/dfrap_api.py` + `scripts/smoke_test.py` | Done; demo numbers reproduced on GPU and CPU (fb: DF-RAP id-sim 0.334, fb: PGD 0.672) |
| CelebA-HQ | Done; 30k PNGs at 256² + `_index.csv`. Overlap with ComGAN's training set = 29,988/30k → accepted (§4.2) |
| `src/compression.py`, `src/metrics.py` (minimal) | Done; checked (png8 lossless, PSNR falls with q, FaceNet self-sim 1.0) |
| `notebooks/01_baseline_visual.ipynb` | Updated 2026-11-22 to the proposal: 3 shields (PGD, DF-RAP, PGD-EOT), 3 judges (FN, ADA, AF), 8-q sweep, PI′ + success rate (provisional τ / $\bar s_{imp}$ from 100 random-impostor ids), M2, judge gap, prior-work metrics; `SHOW_SOURCE` picks the person whose swaps are shown. Targets still random (not matched). Sanity results (12 pairs): PGD broken by q≈85 (PI′_FN ≈ 0.1); DF-RAP and PGD-EOT similar, PI′_FN ≈ 0.35 down to q=80, ≈0.2 at q=70, 0.04–0.15 at q=50; ADA sees more protection than FN, AF ≈ ADA |
| Demographic labels (`annotate_demographics.py`, `src/demographics.py`) | Done 2026-11-22: raw FairFace output `data/celebahq_256/_demographics.csv` (committed); final `ethnicity` = `demographics.load_demographics()`, all non-agreeing (race4, race7) cells reviewed and resolved by manual rules (6,183 / 6,217 ids; White 80.3 %, Black 7.9 %, Asian 6.3 %, Hispanic 3.4 %, Indian 2.1 %); §4.2 |
| AdaFace judge | Done: `metrics.adaface_embedder` (IR-101 WebFace12M, `external/AdaFace`), gate passed (§8.5b) |
| PGD-EOT shield | Done: `src/shields.py`, checks of §3.5 passed. One of the three main RQ1 shields (run at full scale in notebook 03), no longer optional |
| Phase 1 + 2 (RQ1, full scale) | **Run done 2026-11-23** (`notebooks/03_RQ1.ipynb`, 500 sources, 96k rows in `results/rq1/swap_scores.csv`; configs written). τ matched FN 0.588 / ADA 0.255 / AF 0.410, s_imp 0.098 / 0.017 / 0.067, TAR 0.80 / 0.97 / 0.66. Phase 1 exit check passed. DF-RAP never broken in the sweep: PI′ on unseen targets FN 0.45 (q none) → 0.52–0.53 (q 95–85) → 0.38 (q 70) → 0.24 (q 50); ADA/AF similar or higher. Plain PGD broken at q ≈ 80 (FN). PGD-EOT ≈ DF-RAP (+0.03–0.06 at q ≥ 80). Seen − unseen PI′ only +0.02–0.04; flat vs target–t_sh similarity. Clean-swap pass rate FN 0.68–0.75, ADA 0.96–0.98, AF ≈ 1. Not committed yet. Stopped rate + τ breaking point added 2026-12-12 (§4.4, notebook §6.3): DF-RAP and PGD-EOT never broken; PGD at q = 85 (ADA, AF), q = 50 (FN) |
| Phase 3 (RQ2, purifier) | Run done by teammates (2026-12-06 → 12-13): notebook 04 (`configs/rq2*`, N = 5,383 = one photo per training identity), training shields + training as Slurm jobs (`scripts/rq2_*.py`), test evaluation `results/rq2/eval_{scores,quality}.csv` (500 sources, 216k rows), notebook 06. Run used by the report: `runs/rq2/A_main/` (not committed; best.pt = epoch 28, validation PI′_FN 0.0008), logs + config copied to `results/rq2/training/`. Provisional results (AdaFace, unseen): purifier PI′ 0.02–0.04 at every q (DF-RAP alone up to 0.63), 95 % of purified swaps verified vs 96 % unprotected; blur / median PI′ 0.20–0.25; extra JPEG 0.32–0.69; purifier on unprotected photos \|PI′\| ≤ 0.003; PGD / PGD-EOT + purifier ≤ 0.04. **To redo (2026-12-13):** that evaluation used test shields regenerated on the cluster (per-pair AdaFace differences to RQ1 up to 0.24, aggregate PI′ within 0.004) and a checkpoint from another training run → rerun `rq2_eval` on RQ1's stored shields with `runs/rq2/A_main/best.pt`, then re-run notebook 06 and `make_report_figs.py` |
| EOLT code | Action: email the authors |
| Report (`report/`) | Set up 2026-12-10: `main.tex` + `references.bib` replace the Overleaf template (old `draft.tex` / `references_draft.bib` dropped). RQ1, setup, related work, limitations, ethics (draft) and AI-usage appendix written; numbers from `scripts/make_report_figs.py`. Main text = 4 pages incl. ≈0.9 page of red `\reserve` boxes for RQ2. 2026-12-12: team title, author names and date adopted; Related Work cut to 4 references; citations follow each repo's own README; README has a third-party table (citations + licences). 2026-12-12: appendix (single column, no page limit): A pipeline (TikZ, `report/pipeline.tex`) + settings table + how to reproduce, B judge calibration (table + `calibration.pdf`), C extra RQ1 figures (identity transfer, success rate, target generalisation, example swaps), D what did not work, E AI usage. AdaFace is the report's main judge (2026-12-12): Table 1 = AdaFace PI′ + stopped rate, all main-text PI′ numbers, the target-generalisation figure and the example swap (now hq 10711 → hq 29558) use AdaFace. Stopped rate in the report (2026-12-12): τ breaking points in the text, appendix figure `rq1_stopped.pdf` (breaking-point table removed 2026-12-14). 2026-12-13: RQ2 written (§5: purifier and baselines, Table 2 `tables/rq2_main.tex`, Fig. 2 `rq2_protection.pdf`, results, answer; abstract, contribution (iv), limitations, conclusion, ethics); appendix D = extra RQ2 results (judges figure, purified-PI′ and image-quality tables, training curve, example grid) + RQ2 rows in the settings table; the "what did not work" appendix (lost in the 2026-12-12 merge, dangling `app:lessons` reference) restored; FBCNN / DiffPure bib entries removed; figure PDFs written without timestamp. RQ2 numbers provisional until the rerun (red TODO in §5). TODOs: RQ2 numbers after the rerun, which GPU ran RQ2 (compute row), ethics wording check, AI-usage statement. Bib entries marked `[mem]` not verified online |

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
| 2026-11-18 | Keep DF-RAP as the audited shield; add PGD-EOT as optional third shield; EOLT/NullSwap = related/future work | DF-RAP is the compression-robust shield with public code + weights; no established SOTA; EOLT/NullSwap have no public code |
| 2026-11-20 | Resizing out of scope (as DF-RAP); downscale→JPEG only as S1 | DF-RAP excludes resizing; 256² faces aren't resized by platforms; downscaling likely lowers protection further (conservative) |
| 2026-11-20 | Demographically matched evaluation targets (gender, age, ethnicity via FairFace); stay on CelebA-HQ | Realistic attacker, fewer unrealistic swaps, higher ceiling; FairFace dataset lacks identity labels and is lower quality |
| 2026-11-20 | FFHQ only as supplementary test set (S4) | CelebA-HQ already has identity labels + Huang comparison; FFHQ adds EOLT comparability and unseen-by-ComGAN images |
| 2026-11-20 | Three judges: FaceNet (main), AdaFace (independent), ArcFace (optimistic) | Robust measurement; judge gap isolates attack-specific protection |
| 2026-11-20 | τ per judge at FAR = 1e-3 from demographically matched impostors; PI′ with matched-impostor floor as main metric | Scores not comparable across judges; 0 is not the "stranger" level; matched impostors = hard case and match the threat model |
| 2026-11-20 | Report clean-swap success rate as ceiling | Shield success rate is only meaningful if unprotected swaps pass verification |
| 2026-11-20 | Target generalisation (seen $t_{sh}$ vs unseen, PI′ vs sim(t, t_sh)) as RQ1 sub-analysis | Shield optimised against one target; prior work doesn't separate shield target from attacker target |
| 2026-11-20 | Purifier setup A (train on DF-RAP, test on all shields) as main; B = stretch; C = future | Answers RQ2 with one training run; transfer to unseen shields comes free |
| 2026-11-20 | Train / validation / test split by identity; checkpoint on validation | Avoid identity memorisation and test-set tuning |
| 2026-11-20 | PGD-EOT samples QFs from DF-RAP's `qf.txt` (same distribution as ComGAN) | Otherwise DF-RAP vs PGD-EOT confounds "learned vs plain JPEG" with "different QF range" |
| 2026-11-20 | Phase 1 exit = own check (PI′ 95 % CI > 0 on $t_{sh}$, FN and AF); Huang et al. and DCT-SAP dropped | Huang's "≈99 %" is a pixel-distortion rate (mean distance > 0.05), not identity; DCT-SAP has no SimSwap. Prior-work metric = DF-RAP's own (ArcFace < 0.4, L1) |
| 2026-11-20 | One conda env (`dfrap`) for everything, incl. FairFace and AdaFace | Teammates set up a single env |
| 2026-11-20 | One `PROJECT.md` + one proposal (`docs/proposal/proposal.html` / `.pdf`), unversioned file names | Avoid confusion; versions live in git |
| 2026-11-22 | No `outputs/` folder; smoke test only prints numbers | Figures live inline in notebooks; `results/` (eval) and `runs/` (purifier) to be added when needed |
| 2026-11-22 | AdaFace = IR-101 WebFace12M, repo cloned at a pinned commit into `external/` (like DF_RAP), plain resize to 112 + BGR | Best released AdaFace model; passes the genuine ≫ impostor gate without alignment (d′ 4.2); same preprocessing as the other judges |
| 2026-11-22 | PGD-EOT implemented now (`src/shields.py`) rather than as stretch | Cheap (≈2 s per shield, no new dependency); needed in notebook 01 and for C7 |
| 2026-11-22 | DF_RAP moved from `./DF_RAP` to `external/DF_RAP` (next to AdaFace); `setup_dfrap.sh` moves old checkouts | One place for upstream code used as released; only `dfrap_api.DFRAP` and docs changed |
| 2026-11-22 | Keep PGD-EOT as a DF-RAP ablation, not a competitor; no `ComG_woj` (U-Net-only) shield for now | DF-RAP's `ComG` already ends in the same DiffJPEG at the same QFs, so PGD-EOT = DF-RAP minus the learned U-Net; it tells whether JPEG losses are DF-RAP-specific or inherent. Pillow evaluation favours PGD-EOT → never read "PGD-EOT > DF-RAP" as a real-world ranking |
| 2026-11-22 | Notebook 01 uses provisional τ / $\bar s_{imp}$ (random impostors, 100 CelebA-HQ ids) and random targets | Calibration and matched pairs not written yet; superseded by notebook 03 for RQ1 |
| 2026-11-22 | Supplementary S2 dropped; OSN-transmission dataset deleted locally (10.5 GB) | Only needed for S2 and the (done) overlap check; nothing in the code reads it |
| 2026-11-22 | FairFace labels: 4-class `race4_id` per identity (mean probabilities), restricted to identities where the 7-class model doesn't conflict (`race4_ok`); no dlib | Per-person label keeps a person in one group; spot-check showed the 4-class model puts White people in Asian/Indian where the 7-class one is right; CelebA-HQ already aligned; no new dependency |
| 2026-11-22 | `_demographics.csv` committed (`.gitignore` exception in `data/`); FairFace weights deleted after labelling, SHA-256 + source commit recorded | Teammates get the labels without FairFace; disk space |
| 2026-11-22 | Resolve FairFace 4- vs 7-class conflicts by manual rules instead of dropping them (supersedes the `race4_ok` filter); add Hispanic group (race4 Asian ∧ race7 Latino only) | Every conflicted identity inspected: White side reliable, Asian ∧ Latino were Hispanic, other cells clear or dropped (20 ids); keeps 99.7 % of identities. Rules in `src/demographics.py`, raw CSV untouched |
| 2026-11-22 | Also review the non-conflict cells race4 White/Black/Indian ∧ race7 Latino / Middle Eastern: Black/Indian ∧ Latino → Hispanic, Black ∧ Middle Eastern → White, Indian ∧ Middle Eastern → drop, White ∧ any → White | Inspection: race4 Black/Indian with race7 Latino were Hispanic; Hispanic group grows 76 → 213 ids; 34 ids dropped in total |
| 2026-11-22 | RQ1 runs in `notebooks/03_RQ1.ipynb`, calling resumable functions in `src/` (no `experiments/run_rq1.py`, no `make_pairs.py` / `calibrate_tau.py` scripts) | One place to run and read RQ1; shields (PNG) and swap scores (CSV, per source) are written as they go, so a killed kernel resumes |
| 2026-12-09 | PGD-EOT is one of the three main shields (RQ1 and C7), no longer "optional / stretch"; wording in §0, §3.5, §4.1, §4.5, §4.6, §5, §7 updated | Implemented 2026-11-22 and already run at full scale in notebook 03; DF-RAP vs PGD-EOT isolates what ComGAN's learning adds and checks EOLT's ranking |
| 2026-11-22 | Splits 500 test / 300 validation / rest train (random by identity); targets from test-split photos of other identities | Proposal sizes; train (~26k photos) serves τ calibration now and the purifier later; test photos stay untouched by calibration |
| 2026-11-22 | Gender / age per identity by majority vote over photos | CelebA `Male` / `Young` are per photo and disagree within a person; per-identity labels keep a person in one group, as ethnicity |
| 2026-11-22 | τ from 1M matched impostor pairs, uniform over all same-group pairs, pooled; random impostors as sensitivity; configs as JSON (`tau.json`, `rq1.json`) written once | Proposal §4.4; PyYAML not in the env (no new dependency) |
| 2026-11-22 | Bootstrap CIs resample sources, not pairs | The 6 pairs of a source share the same δ (correlated); resampling pairs would give too narrow CIs |
| 2026-12-10 | Report lives in the repo (`report/main.tex`, one `references.bib`), figures and table rows generated by `scripts/make_report_figs.py`; RQ2 gets ≈0.9 of the 4 pages; success rate read through AdaFace, protection through PI′ (FaceNet main) | Numbers stay in sync with `results/`; FaceNet's clean-swap pass rate is only 0.68, which inflates its success rates, while AdaFace accepts 96 % of clean swaps |
| 2026-12-12 | Report: team's title ("How Safe Is Your Selfie? …"), authors and date; Related Work cut to PGD, DF-RAP, EOLT, Hönig et al.; every code/model/dataset cited as its README asks (incl. DiffJPEG, facenet-pytorch, Pillow); README lists them with licences | Shorter related work leaves more room for RQ2; course requires external libraries, models and datasets to be cited |
| 2026-12-12 | **AdaFace replaces FaceNet as main judge** (report Table 1 and all main-text numbers; figures list AdaFace first; `MAIN` in `make_report_figs.py`). Decided after the RQ1 sweep and stated as such in the report | FaceNet verifies only 68 % of clean swaps and its τ lies inside the clean-swap scores, so its pass/fail verdicts hinge on borderline pairs; AdaFace has the best calibration (d′ 4.9 vs 3.6, TAR 0.97 vs 0.80) and verifies 96 %. One judge for both PI′ and the stopped rate keeps Table 1 readable. All judges agree on every trend; AdaFace shows more protection than FaceNet, so the switch does not favour the attacker. Open: RQ2 checkpoint selection (§4.7) still says FN |
| 2026-12-12 | Report appendix holds the pipeline, every setting, calibration, the extra RQ1 figures and a "what did not work" list; appendix floats pinned in order (`float`, `[H]`) | Appendix has no page limit; keeps the 4-page main text for results and RQ2 while making the work reproducible |
| 2026-12-12 | Add the stopped rate and a τ-based breaking point (stopped < 0.1) next to PI′ and its breaking point (`metrics.stopped_table`, notebook 03 §6.3); PI′ stays the main metric | A swap that still passes τ is a working attack, and PI′ ≈ 0.6 still lets ~20 % of swaps pass ADA / AF (DF-RAP, q = 92). The raw success rate counts FN's ~32 % of clean swaps that fail anyway; the stopped rate does not. The τ verdict also depends on where τ falls among the clean-swap scores (PGD unseen: τ breaking q = 50 for FN vs 85 for ADA / AF; PI′: 80 / 70 / 80), so PI′ stays the judge-comparable measure. Cut 0.1 = PI′'s, set after the RQ1 run (post hoc) |
| 2026-12-06 | RQ2 purifier code in `src/purifier/` (resumable, write-once `configs/rq2*`); long steps as Slurm scripts, notebooks 04–05 for decisions and figures (from `RQ2_SETUP.md`) | Shield generation and training take hours on the cluster; notebooks would die with the connection |
| 2026-12-06 | Purifier training set spread over identities (one photo per training identity first), N fixed in notebook 04 §2 from the measured time per shield → N = 5,383 (from `RQ2_SETUP.md`) | Most identity diversity for a given compute budget; test faces are always unseen |
| 2026-12-06 | Validation = 100 validation sources × (t_sh + 1 matched target) × q ∈ {92, 85, 70}, FaceNet PI′ after every epoch; best checkpoint = lowest PI′ (from `RQ2_SETUP.md`) | Cheap enough per epoch, independent judge, never test |
| 2026-12-13 | RQ2 test evaluation to be re-run on RQ1's stored test shields (`data/rq1/shields/`, copied to the cluster) with the copied run's checkpoint (`runs/rq2/A_main/best.pt`, epoch 28); the report describes that run | The first evaluation used test shields regenerated on the cluster (GPU non-determinism: per-pair AdaFace differences to RQ1 up to 0.24, aggregates within 0.004) and a checkpoint from another training run (C6 PSNR differs by up to 2.8 dB on the same inputs): the report must describe one purifier, evaluated on RQ1's shields |
| 2026-12-13 | FBCNN and DiffPure baselines and λ₃ tuning dropped, not mentioned in the report (bib entries removed); the submitted proposal is left unchanged | Time; the purifier already breaks the shield at every q, and the training-free baselines (extra JPEG, blur, median) answer whether a learned purifier is needed |
| 2026-12-13 | Purifier checkpoint stays chosen by FaceNet PI′ on validation (§4.7); RQ2 is reported with AdaFace (main) and the two other judges. Resolves the open note of 2026-12-12 | Selection should not use the main judge; all three judges agree (purified PI′ ≤ 0.05 under each) |
| 2026-12-13 | Ethics: purifier weights not released (code is); no claim that DF-RAP's authors were informed; the report says swaps are scored on the fly and not stored, except a few dataset examples in figures (notebook 06's committed figures included) | Team decision; keeps the ethics statement truthful |
| 2026-12-14 | Keep the 0.1 "broken" cut for PI′ and the stopped rate, but state in the report that it is a convention (§3 metrics text) and how far it could move without changing a verdict (Table 5 caption; printed by `make_report_figs.py`) | No natural threshold exists, and a lower cut (e.g. 0.01) would hide PGD's collapse; too late to reframe the report around values only. Lowest value in the sweep: DF-RAP PI′ 0.241 / stopped 0.167, PGD-EOT 0.205 / 0.106, PGD 0.035 / 0.000, so only PGD's breaking point depends on the cut |
| 2026-12-14 | Remove the breaking-point table (Table 5, `tables/breaking.tex`, `table_breaking`) from the report; describe DF-RAP by its lowest PI′ instead of "never broken" ("never drops below 0.24, at any quality, under any judge or on either target set; PGD: 0.035") | A verdict against an arbitrary cut is vague and uninformative; the measured floor says the same thing with a number. The 0.1 cut stays only as a reference line in the figures and for PGD's collapse in the text |
