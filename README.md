# Deepfake Shield Audit
Is social-media compression a vulnerability factor for anti-deepfake shields?
We audit DF-RAP against SimSwap under compression, and train a U-Net to strip the shield.

## Pipeline
CelebA-HQ -> DF-RAP (shield) -> compression -> U-Net (purify) -> SimSwap -> FaceNet (score)

## Setup
pip install -r requirements.txt
