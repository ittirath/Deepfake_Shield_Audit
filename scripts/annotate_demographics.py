"""Demographic labels for CelebA-HQ: CelebA gender/age + FairFace ethnicity (PROJECT.md §4.2).

One-off: the output CSV is committed (git-ignore exception) and the FairFace weights are deleted afterwards.
To regenerate, re-download the weights (README → Demographic labels) and re-run.

Inputs:
  data/celebahq_256/{hq_idx:05d}.png + _index.csv       made by prepare_celebahq.py (hq_idx, celeba_file, identity)
  data/celeba/Anno/list_attr_celeba.txt                 CelebA attributes (Male, Young), ±1
  external/FairFace/fairface_alldata_4race_20191111.pt  FairFace 4-class ResNet-34 (used for matching)
  external/FairFace/res34_fair_align_multi_7_20190809.pt FairFace 7-class ResNet-34 (comparison only)

FairFace inference follows predict.py of github.com/dchen236/FairFace @ 74b4f93, except that dlib detection and
alignment are skipped (CelebA-HQ faces are already aligned). Both networks are torchvision ResNet-34s with an
18-output head; predict.py reads race from the first 4 (resp. 7) outputs, and gender = [7:9], age = [9:18] of the
7-class model. Each slice gets its own softmax.

Output: data/celebahq_256/_demographics.csv, one row per image:
  hq_idx, celeba_file, identity
  male, young            CelebA attributes (0/1)
  race4, race4_conf      FairFace 4-class prediction for this image + its softmax probability
  p_white … p_indian     the 4 race4 probabilities
  race4_id               per-identity label = argmax of the mean race4 probabilities over that identity's images
                         (one ethnicity per person)
  race4_id_agree         share of that identity's images whose own race4 equals race4_id
  race7, race7_conf      FairFace 7-class prediction for this image
  race7_id               per-identity 7-class label (argmax of the mean race7 probabilities)
  race4_ok               0 when the two models clearly conflict, i.e.
                         race7_id is one of the shared groups (White, Black, Indian, East/Southeast Asian → Asian) and
                         maps to a different group than race4_id. Latino_Hispanic / Middle Eastern have no 4-class
                         counterpart: compatible with White, Black and Indian, but not with Asian. Spot-check
                         (2026-11-22): the 4-class model puts many White people in Asian/Indian, where the 7-class
                         model is usually right; the Asian ∧ Latino cases left after that were mostly not Asian, the
                         Indian ∧ Latino ones about half Indian.
                         → The FINAL label for matching is `ethnicity` from src/demographics.py: race4_id where
                           race4_ok, conflicts resolved by manually set rules (notebooks/02_demographic_labels.ipynb).
  ff_male                FairFace gender from the 7-class model (sanity check against CelebA's Male)

Labels are predictions, used only to build pairs and calibrate τ; never reported per person.

Usage (dfrap env, ~a few minutes on GPU):
  python scripts/annotate_demographics.py
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from PIL import Image
from torchvision import transforms as T

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FAIRFACE = ROOT / "external" / "FairFace"
W4 = FAIRFACE / "fairface_alldata_4race_20191111.pt"
W7 = FAIRFACE / "res34_fair_align_multi_7_20190809.pt"

# Label order from predict.py (dchen236/FairFace @ 74b4f93)
RACE4 = ["White", "Black", "Asian", "Indian"]
RACE7 = ["White", "Black", "Latino_Hispanic", "East Asian", "Southeast Asian", "Indian", "Middle Eastern"]
# gender slice [7:9] of the 7-class model = [Male, Female]
RACE7_TO_4 = {"White": "White", "Black": "Black", "Indian": "Indian", "East Asian": "Asian", "Southeast Asian": "Asian"}

TF = T.Compose([   # predict.py's transform without ToPILImage (we load with PIL directly)
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


class Images(torch.utils.data.Dataset):
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return TF(Image.open(self.paths[i]).convert("RGB"))


def load_fairface(path, device):
    model = torchvision.models.resnet34(pretrained=False)   # pretrained=True would only download ImageNet weights
    model.fc = nn.Linear(model.fc.in_features, 18)
    model.load_state_dict(torch.load(path, map_location="cpu"))
    return model.eval().to(device)


def read_attributes(path, names=("Male", "Young")):
    """CelebA file name → {attribute: 0/1} for the requested attributes."""
    with open(path) as f:
        f.readline()                                  # line 1: number of images
        cols = f.readline().split()                   # line 2: attribute names
        idx = [cols.index(n) for n in names]
        rows = {}
        for line in f:
            parts = line.split()
            rows[parts[0]] = [int(parts[1 + k] == "1") for k in idx]
    return pd.DataFrame.from_dict(rows, orient="index", columns=[n.lower() for n in names])


@torch.no_grad()
def predict(paths, batch, workers, device):
    m4, m7 = load_fairface(W4, device), load_fairface(W7, device)
    loader = torch.utils.data.DataLoader(Images(paths), batch_size=batch, num_workers=workers)
    p4, p7, pg = [], [], []
    for k, x in enumerate(loader, 1):
        x = x.to(device)
        o4, o7 = m4(x), m7(x)
        p4.append(F.softmax(o4[:, :4], 1).cpu())
        p7.append(F.softmax(o7[:, :7], 1).cpu())
        pg.append(F.softmax(o7[:, 7:9], 1).cpu())
        if k % 50 == 0 or k == len(loader):
            print(f"  {min(k * batch, len(paths))}/{len(paths)}", flush=True)
    return torch.cat(p4).numpy(), torch.cat(p7).numpy(), torch.cat(pg).numpy()


def summary(df):
    pct = lambda s: (s.value_counts(normalize=True) * 100).round(1).to_string()
    ids = df.drop_duplicates("identity")
    print(f"\n{len(df)} images, {len(ids)} identities")
    print("\nrace4 per image (%):\n" + pct(df.race4))
    print("\nrace4_id per identity (%):\n" + pct(ids.race4_id))
    print("\nrace7 per image (%):\n" + pct(df.race7))
    print("\nrace4 (rows) × race7 (cols), images:\n" + pd.crosstab(df.race4, df.race7).to_string())
    print(f"\nFairFace gender = CelebA Male: {(df.ff_male == df.male).mean() * 100:.1f} % of images")
    print(f"race4 = race4_id: {(df.race4 == df.race4_id).mean() * 100:.1f} % of images; "
          f"identities with mixed per-image labels: {(ids.race4_id_agree < 1).mean() * 100:.1f} %")
    print(f"low-confidence images (race4_conf < 0.6): {(df.race4_conf < 0.6).sum()}")
    print("\nrace4_id (rows) × race7_id (cols), identities:\n" + pd.crosstab(ids.race4_id, ids.race7_id).to_string())
    print(f"race4_ok: {ids.race4_ok.sum()} / {len(ids)} identities ({ids.race4_ok.mean() * 100:.1f} %), "
          f"{df.race4_ok.sum()} images")
    print("\nrace4_id per identity, race4_ok only (%):\n" + pct(ids[ids.race4_ok == 1].race4_id))
    ok = df[df.race4_ok == 1]
    g = ok.groupby(["male", "young", "race4_id"]).agg(images=("hq_idx", "size"), identities=("identity", "nunique"))
    print("\n(male, young, race4_id) groups, race4_ok only:\n" + g.to_string())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", type=Path, default=DATA / "celebahq_256")
    ap.add_argument("--attr", type=Path, default=DATA / "celeba" / "Anno" / "list_attr_celeba.txt")
    ap.add_argument("--out", type=Path, default=DATA / "celebahq_256" / "_demographics.csv")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=0)   # >0 forks the process: OOM risk next to VS Code
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    df = pd.read_csv(args.images / "_index.csv")
    df = df.join(read_attributes(args.attr), on="celeba_file")
    assert df[["male", "young"]].notna().all().all(), "some CelebA-HQ images have no CelebA attributes"
    paths = [args.images / f"{i:05d}.png" for i in df.hq_idx]
    print(f"FairFace on {len(paths)} images ({device})")
    p4, p7, pg = predict(paths, args.batch, args.workers, device)

    df["race4"] = np.array(RACE4)[p4.argmax(1)]
    df["race4_conf"] = p4.max(1)
    for k, name in enumerate(RACE4):
        df[f"p_{name.lower()}"] = p4[:, k]
    mean_p = df.groupby("identity")[[f"p_{n.lower()}" for n in RACE4]].transform("mean").to_numpy()
    df["race4_id"] = np.array(RACE4)[mean_p.argmax(1)]
    df["race4_id_agree"] = (df.race4 == df.race4_id).groupby(df.identity).transform("mean")
    df["race7"] = np.array(RACE7)[p7.argmax(1)]
    df["race7_conf"] = p7.max(1)
    mean_p7 = pd.DataFrame(p7).groupby(df.identity.to_numpy()).transform("mean").to_numpy()
    df["race7_id"] = np.array(RACE7)[mean_p7.argmax(1)]
    mapped = df.race7_id.map(RACE7_TO_4)                                      # NaN for Latino_Hispanic / Middle Eastern
    df["race4_ok"] = ((mapped.isna() & (df.race4_id != "Asian")) | (mapped == df.race4_id)).astype(int)
    df["ff_male"] = (pg.argmax(1) == 0).astype(int)

    df.to_csv(args.out, index=False, float_format="%.3f")
    summary(df)
    print(f"\n→ {args.out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
