"""RQ2: learned purifier that strips the shield after JPEG compression.

    purifier.model      residual U-Net P(x̃) = x̃ − r(x̃), save / load checkpoints
    purifier.data       training / validation images, training shields (PNG), on-the-fly JPEG dataset
    purifier.losses     λ1·L1 + λ2·LPIPS + λ3·(1 − cos ArcFace)
    purifier.train      resumable training loop + validation PI′ (FaceNet) for checkpoint selection
    purifier.spectra    what the purifier has to remove: frequency content of δ, share surviving JPEG

    purifier.config     configs/rq2.json (write-once) + helpers shared by notebooks 04–05 and the Slurm scripts

    purifier.evaluate   test evaluation on the RQ1 pairs (C1, C3–C7, baselines); run by scripts/rq2_eval.py, plotted in notebook 06
"""
