#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────
# setup_dfrap.sh
# Prepares DF_RAP/ and data/ (both git-ignored) so every team member ends up with the same thing:
#   1. clones DF_RAP at a pinned commit (if not already there)
#   2. extracts the ComGAN/PertG zip you downloaded manually
#   3. verifies the weights by SHA-256 (they must be the Google Drive "old" versions)
#   4. extracts the OSN-transmission dataset zip (if present)
#   5. extracts CelebAMask-HQ.zip (CelebA-HQ images + mapping to CelebA) and checks the CelebA identity file
#
# All downloads are MANUAL (see README → Setup). This script never downloads anything.
# It is idempotent: re-run it as many times as you like.
#
# Usage (from anywhere):
#   bash scripts/setup_dfrap.sh
# ─────────────────────────────────────────────────────────────

set -euo pipefail   # -e: stop on first error | -u: error on undefined variable | pipefail: a failing pipe step fails the pipe

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO="$ROOT/DF_RAP"
DFRAP_URL="https://github.com/ZOMIN28/DF_RAP.git"
DFRAP_COMMIT="14eb38f00ee18879db9d3ae95d779821fd8fce77"   # upstream main as of 2026-11-12

ok()   { echo "  ✔ $*"; }
warn() { echo "  ⚠ $*"; }
fail() { echo "  ✘ $*" >&2; exit 1; }

echo "📁 Project: $ROOT"

# 1️⃣ DF_RAP code at the pinned commit
echo "1. DF_RAP repository"
if [ ! -d "$REPO/.git" ]; then
  git clone -q "$DFRAP_URL" "$REPO"
  git -C "$REPO" checkout -q "$DFRAP_COMMIT"
  ok "cloned at ${DFRAP_COMMIT:0:7}"
elif [ "$(git -C "$REPO" rev-parse HEAD)" = "$DFRAP_COMMIT" ]; then
  ok "present at ${DFRAP_COMMIT:0:7}"
else
  warn "DF_RAP is at $(git -C "$REPO" rev-parse --short HEAD), expected ${DFRAP_COMMIT:0:7} (left untouched)"
fi
# DF_RAP has its own .git, so VS Code lists it as a second repository: hide our downloads and Python caches from it
# (.git/info/exclude is a local, uncommitted .gitignore) so that only real edits to DF_RAP's code show up there
EXCL="$REPO/.git/info/exclude"
for pat in '__pycache__/' '/checkpoints/ComGAN/' '/checkpoints/PertG/' '/checkpoints/checkpoints.zip' \
           '/SimSwap/arcface_model/' '/SimSwap/checkpoints/' '/data/OSN-transmission_mini_CelebA/' '/data/OSN-transmission_mini_CelebA.zip'; do
  grep -qxF "$pat" "$EXCL" || echo "$pat" >> "$EXCL"
done
# We use DF_RAP as released: our code lives in src/ and imports from it, DF_RAP's own files are never edited
if [ -n "$(git -C "$REPO" status --porcelain --untracked-files=no)" ]; then
  warn "DF_RAP's code has local edits (git -C DF_RAP diff); restore with: git -C DF_RAP checkout -- ."
fi

# 2️⃣ ComGAN & PertG: checkpoints.zip contains a top-level "checkpoints/" folder → extract it INTO DF_RAP/
echo "2. ComGAN / PertG"
CK_ZIP="$REPO/checkpoints/checkpoints.zip"
COMG="$REPO/checkpoints/ComGAN/ComG_model.pt"
if [ -f "$COMG" ]; then
  ok "already extracted"
elif [ -f "$CK_ZIP" ]; then
  unzip -q -n "$CK_ZIP" -d "$REPO"   # -n: never overwrite | lands in DF_RAP/checkpoints/{ComGAN,PertG}/
  ok "extracted $CK_ZIP"
else
  fail "missing ${CK_ZIP#$ROOT/} → download 'ComGAN & PertG' (README, Setup step 3)"
fi

# 3️⃣ Weights checksums. arcface_checkpoint.tar is a PyTorch pickle despite its name: it must NOT be extracted.
echo "3. Weights"
check() {   # $1 = path relative to DF_RAP/, $2 = expected sha256
  local f="$REPO/$1"
  [ -f "$f" ] || fail "missing DF_RAP/$1 (README, Setup step 3)"
  [ "$(sha256sum "$f" | cut -d' ' -f1)" = "$2" ] || fail "checksum mismatch for DF_RAP/$1 (wrong version? use the Google Drive links in the README)"
  ok "$(du -h "$f" | cut -f1)  DF_RAP/$1"
}
check "SimSwap/arcface_model/arcface_checkpoint.tar"   c32fab2e978b25def0c201b5b5948e7068944d113438105b5b291f145393c95a
check "SimSwap/checkpoints/people/latest_net_G.pth"    24caf144e9aabd5acd1127b06f13ed3528240adb9e747d77a94ac3f33e672330
check "checkpoints/ComGAN/ComG_model.pt"               ce048a1ad0a82d13c7328eb5b9a73dca88133ce5cf365406b0a2a6af2f4b079c

# 4️⃣ OSN-transmission mini CelebA (5.5 GB zip → 30k originals + 4 × 7.5k platform-transmitted images)
echo "4. OSN-transmission dataset"
DS_DIR="$REPO/data/OSN-transmission_mini_CelebA"
DS_ZIP="$REPO/data/OSN-transmission_mini_CelebA.zip"
if [ -d "$DS_DIR/original_images" ]; then
  ok "already extracted"
elif [ -f "$DS_ZIP" ]; then
  echo "  … extracting (a few minutes)"
  unzip -q -n "$DS_ZIP" -d "$REPO/data"
  ok "extracted (you may now delete ${DS_ZIP#$ROOT/})"
else
  warn "not found at ${DS_ZIP#$ROOT/} (needed to build the pair list, README Setup step 3)"
fi
if [ -d "$DS_DIR/original_images" ]; then
  n=$(find "$DS_DIR/original_images" -name '*.png' | wc -l)
  [ "$n" -eq 30000 ] && ok "$n original images" || warn "$n original images (expected 30000)"
fi

# 5️⃣ Our dataset: CelebA-HQ (from CelebAMask-HQ) + CelebA identity labels (PROJECT.md §4.2)
echo "5. CelebA-HQ"
HQ_ZIP="$ROOT/data/CelebAMask-HQ.zip"
HQ="$ROOT/data/CelebAMask-HQ"
if [ ! -d "$HQ/CelebA-HQ-img" ] && [ -f "$HQ_ZIP" ]; then
  echo "  … extracting CelebAMask-HQ.zip (a few minutes)"
  unzip -q -n "$HQ_ZIP" -d "$ROOT/data"   # zip contains a top-level CelebAMask-HQ/ folder
  ok "extracted (you may now delete data/CelebAMask-HQ.zip)"
fi
if [ -d "$HQ/CelebA-HQ-img" ]; then
  n=$(find "$HQ/CelebA-HQ-img" -name '*.jpg' | wc -l)
  [ "$n" -eq 30000 ] && ok "$n CelebA-HQ images (1024×1024)" || warn "$n CelebA-HQ images (expected 30000)"
else
  warn "missing data/CelebAMask-HQ.zip (README, Setup step 4)"
fi
for f in "CelebAMask-HQ/CelebA-HQ-to-CelebA-mapping.txt" "celeba/Anno/identity_CelebA.txt" "celeba/Anno/list_attr_celeba.txt"; do
  [ -f "$ROOT/data/$f" ] && ok "data/$f" || warn "missing data/$f (README, Setup step 4)"
done
if [ -f "$ROOT/data/celebahq_256/_index.csv" ]; then
  ok "data/celebahq_256/ prepared"
else
  warn "data/celebahq_256/ not prepared yet → python scripts/prepare_celebahq.py"
fi

echo "🎉 Done. Verify with:  python scripts/smoke_test.py"
