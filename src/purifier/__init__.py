"""RQ2: learned purifier that strips the shield after JPEG compression (PROJECT.md §4.7).

    purifier.model      residual U-Net P(x̃) = x̃ − r(x̃), save / load checkpoints
    purifier.data       training / validation images, training shields (PNG), on-the-fly JPEG dataset
    purifier.losses     λ1·L1 + λ2·LPIPS + λ3·(1 − cos ArcFace)
    purifier.train      resumable training loop + validation PI′ (FaceNet) for checkpoint selection
    purifier.spectra    what the purifier has to remove: frequency content of δ, share surviving JPEG

    purifier.config     configs/rq2.json (write-once) + helpers shared by notebooks 04–05 and the Slurm scripts

Evaluation on the test pairs (C4–C7, baselines) comes later, in `src/rq2.py` + notebook 06.
"""
