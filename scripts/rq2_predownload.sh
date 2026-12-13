#!/bin/bash
# One-time, on the Izar FRONTEND (it has internet; compute nodes may not): cache the pretrained weights that
# facenet-pytorch (FaceNet judge) and lpips (AlexNet backbone of the LPIPS loss) download on first use.
set -e
python -c "
from facenet_pytorch import InceptionResnetV1; InceptionResnetV1(pretrained='vggface2')
import lpips; lpips.LPIPS(net='alex', verbose=False)
print('✔ FaceNet + LPIPS weights cached in ~/.cache/torch')"
