# RQ2 training — files and how to run (add the useful parts to PROJECT.md §8.2 / §11 / §12)

## New files
src/purifier/            config.py · data.py · model.py · losses.py · train.py · spectra.py
scripts/                 rq2_shields.py · rq2_train.py · rq2_predownload.sh
slurm/                   rq2_shields.sbatch · rq2_train.sbatch · jupyter.sbatch
notebooks/               04_purifier_data.ipynb · 05_purifier_train.ipynb
configs/ (written once by notebook 04 §2, commit them)   rq2.json · rq2_train_images.csv · rq2_val_pairs.csv

## Add to .gitignore
logs/
runs/

## Order (Izar)
0. frontend, once:  bash scripts/rq2_predownload.sh ;  ~/miniforge3/bin/pip install jupyterlab ;  mkdir -p logs
1. sbatch slurm/jupyter.sbatch → notebook 04, sections 1–5 (fixes N, writes configs, pilot shields, figures)
2. sbatch slurm/rq2_shields.sbatch          (hours; resubmit if it stops)
3. notebook 05 §1–3 (checks + baseline), then  sbatch slurm/rq2_train.sbatch
4. notebook 05 §5–8 (curves, figures, summary)

## Decision log lines (PROJECT.md §12)
| date | RQ2 purifier code in src/purifier (resumable, write-once configs/rq2*); long steps as Slurm scripts, notebooks 04–05 for decisions and figures | Shield generation and training take hours on Izar; notebooks would die with the connection |
| date | Training set spread over identities (one photo per training identity first), N fixed in notebook 04 §2 from measured time per shield | Most identity diversity for a given compute budget; test faces are always unseen |
| date | Validation = 100 validation sources × (t_sh + 1 matched target) × q ∈ {92, 85, 70}, FaceNet PI′ every epoch; best checkpoint = lowest PI′ | Cheap enough per epoch, independent judge, never test |
