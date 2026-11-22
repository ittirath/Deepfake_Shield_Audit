#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────
# setup_dfrap.sh
# Prepares external/ (DF_RAP, AdaFace) and data/ (both git-ignored) so every team member ends up with the same thing:
#   1. clones the upstream repos at pinned commits: external/DF_RAP (the shield) and external/AdaFace (a judge);
#      moves an old top-level DF_RAP/ into external/
#   2. extracts the ComGAN/PertG zip you downloaded manually
#   3. verifies the DF_RAP weights by SHA-256 (they must be the Google Drive "old" versions)
#   4. extracts CelebAMask-HQ.zip (CelebA-HQ images + mapping to CelebA) and checks the CelebA identity file
#   5. verifies the AdaFace weights by SHA-256
#
# All downloads are MANUAL (see README → Setup). This script never downloads anything.
# It is idempotent: re-run it as many times as you like.
#
# Usage (from anywhere):
#   bash scripts/setup_dfrap.sh
# ─────────────────────────────────────────────────────────────

set -euo pipefail   # -e: stop on first error | -u: error on undefined variable | pipefail: a failing pipe step fails the pipe

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO="$ROOT/external/DF_RAP"
DFRAP_URL="https://github.com/ZOMIN28/DF_RAP.git"
DFRAP_COMMIT="14eb38f00ee18879db9d3ae95d779821fd8fce77"   # upstream main as of 2026-11-12

ok()   { echo "  ✔ $*"; }
warn() { echo "  ⚠ $*"; }
fail() { echo "  ✘ $*" >&2; exit 1; }

echo "📁 Project: $ROOT"
mkdir -p "$ROOT/external"

# 0️⃣ DF_RAP used to live at the project root (until 2026-11-22): move it, with its weights and data, into external/
if [ -d "$ROOT/DF_RAP" ] && [ ! -e "$REPO" ]; then
  mv "$ROOT/DF_RAP" "$REPO"
  echo "  ↪ moved DF_RAP/ → external/DF_RAP/ (restart any open notebook kernel)"
elif [ -d "$ROOT/DF_RAP" ]; then
  warn "both DF_RAP/ and external/DF_RAP/ exist: the code uses external/DF_RAP/, delete the old one when you're sure"
fi

# 1️⃣ Upstream code at pinned commits. Both are cloned before any check can stop the script, because the weights of
#    step 3 and step 5 go *inside* these folders
clone_pinned() {   # $1 = folder, $2 = url, $3 = commit
  local name="${1#$ROOT/}"
  if [ ! -d "$1/.git" ]; then
    [ -e "$1" ] && fail "$name exists but is not a git clone (weights put there too early?): move it away and re-run"
    git clone -q "$2" "$1"
    git -C "$1" checkout -q "$3"
    ok "$name cloned at ${3:0:7}"
  elif [ "$(git -C "$1" rev-parse HEAD)" = "$3" ]; then
    ok "$name present at ${3:0:7}"
  else
    warn "$name is at $(git -C "$1" rev-parse --short HEAD), expected ${3:0:7} (left untouched)"
  fi
  # we use them as released: our code lives in src/ and imports from them, their own files are never edited
  if [ -n "$(git -C "$1" status --porcelain --untracked-files=no)" ]; then
    warn "$name has local edits (git -C $name diff); restore with: git -C $name checkout -- ."
  fi
}
ADA="$ROOT/external/AdaFace"
ADA_URL="https://github.com/mk-minchul/AdaFace.git"
ADA_COMMIT="c60eaa786a42c03444f3df7096dbaf9d57ae010d"   # upstream master as of 2026-11-22
echo "1. Upstream repositories"
clone_pinned "$REPO" "$DFRAP_URL" "$DFRAP_COMMIT"   # DF_RAP: the audited shield (+ SimSwap, ComGAN, DiffJPEG)
clone_pinned "$ADA" "$ADA_URL" "$ADA_COMMIT"        # AdaFace: second independent judge (src/metrics.py loads its net.py)
# DF_RAP has its own .git, so VS Code lists it as a second repository: hide our downloads and Python caches from it
# (.git/info/exclude is a local, uncommitted .gitignore) so that only real edits to DF_RAP's code show up there
EXCL="$REPO/.git/info/exclude"
for pat in '__pycache__/' '/checkpoints/ComGAN/' '/checkpoints/PertG/' '/checkpoints/checkpoints.zip' \
           '/SimSwap/arcface_model/' '/SimSwap/checkpoints/'; do
  grep -qxF "$pat" "$EXCL" || echo "$pat" >> "$EXCL"
done
grep -qxF '/pretrained/' "$ADA/.git/info/exclude" || echo '/pretrained/' >> "$ADA/.git/info/exclude"   # same for AdaFace

# 2️⃣ ComGAN & PertG: checkpoints.zip contains a top-level "checkpoints/" folder → extract it INTO external/DF_RAP/
echo "2. ComGAN / PertG"
CK_ZIP="$REPO/checkpoints/checkpoints.zip"
COMG="$REPO/checkpoints/ComGAN/ComG_model.pt"
if [ -f "$COMG" ]; then
  ok "already extracted"
elif [ -f "$CK_ZIP" ]; then
  unzip -q -n "$CK_ZIP" -d "$REPO"   # -n: never overwrite | lands in external/DF_RAP/checkpoints/{ComGAN,PertG}/
  ok "extracted $CK_ZIP"
else
  fail "missing ${CK_ZIP#$ROOT/} → download 'ComGAN & PertG' (README, Setup step 3)"
fi

# 3️⃣ Weights checksums. arcface_checkpoint.tar is a PyTorch pickle despite its name: it must NOT be extracted.
echo "3. Weights"
check() {   # $1 = path relative to external/DF_RAP/, $2 = expected sha256
  local f="$REPO/$1"
  [ -f "$f" ] || fail "missing external/DF_RAP/$1 (README, Setup step 3)"
  [ "$(sha256sum "$f" | cut -d' ' -f1)" = "$2" ] || fail "checksum mismatch for external/DF_RAP/$1 (wrong version? use the Google Drive links in the README)"
  ok "$(du -h "$f" | cut -f1)  external/DF_RAP/$1"
}
check "SimSwap/arcface_model/arcface_checkpoint.tar"   c32fab2e978b25def0c201b5b5948e7068944d113438105b5b291f145393c95a
check "SimSwap/checkpoints/people/latest_net_G.pth"    24caf144e9aabd5acd1127b06f13ed3528240adb9e747d77a94ac3f33e672330
check "checkpoints/ComGAN/ComG_model.pt"               ce048a1ad0a82d13c7328eb5b9a73dca88133ce5cf365406b0a2a6af2f4b079c

# 4️⃣ Our dataset: CelebA-HQ (from CelebAMask-HQ) + CelebA identity labels (PROJECT.md §4.2)
echo "4. CelebA-HQ"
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

# 5️⃣ AdaFace weights (second independent judge, PROJECT.md §4.4). The repo itself was cloned in step 1
echo "5. AdaFace weights"
ADA_CKPT="$ADA/pretrained/adaface_ir101_webface12m.ckpt"
if [ ! -f "$ADA_CKPT" ]; then
  warn "missing external/AdaFace/pretrained/adaface_ir101_webface12m.ckpt (README, Setup step 3)"
elif [ "$(sha256sum "$ADA_CKPT" | cut -d' ' -f1)" = "0e7a3238d2a50f3fe3860782534928ac7cb2598977cf897f6869fd5ac2493fd0" ]; then
  ok "$(du -h "$ADA_CKPT" | cut -f1)  external/AdaFace/pretrained/adaface_ir101_webface12m.ckpt"
else
  fail "checksum mismatch for external/AdaFace/pretrained/adaface_ir101_webface12m.ckpt (incomplete download?)"
fi

echo "🎉 Done. Verify with:  python scripts/smoke_test.py"
