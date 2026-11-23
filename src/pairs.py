"""Identity splits and demographically matched (source, target) pairs (PROJECT.md §4.2).

Labels per **identity** (a person stays in one group):
  * ethnicity : `demographics.load_demographics()` (FairFace + manual rules; identities without a label are excluded)
  * male, young : majority vote over the person's images. CelebA's `Male` / `Young` are per image and disagree within
    a person (Young for ~13 % of identities, Male for ~3 %); a tie counts as 1.
  * group = (male, young, ethnicity)

Splits are by identity: test (RQ1 sources and targets), validation (RQ2 model selection), train (τ calibration now,
purifier training in RQ2). Each test identity gives one source photo; its targets are the fixed shield target t_sh
(seen by the shield) plus `n_targets` photos of *other* test identities from the same group (unseen). If the group has
fewer than `min_group_images` eligible test photos (or too few identities), the targets are matched on (male, young)
only and the pair is flagged `match_level = "gender+age"`.

    images = pairs.image_table()                          # one row per image, with identity-level labels
    splits = pairs.make_splits(images, n_test=500, n_validation=300, seed=0)
    sources = pairs.choose_sources(images, splits, seed=0)
    pair_table = pairs.make_pairs(sources, images, splits, n_targets=5, seed=0)
"""
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import compression
import demographics

ROOT = Path(__file__).resolve().parents[1]
IMAGE_DIR = ROOT / "data" / "celebahq_256"
T_SH_NAME = "t_sh"                       # `target` value of the shield-target pair
FULL_MATCH, FALLBACK_MATCH, SHIELD_TARGET = "gender+age+ethnicity", "gender+age", "shield target (fixed)"


def image_path(hq_idx):
    """PNG of one CelebA-HQ image at 256 px."""
    return IMAGE_DIR / f"{int(hq_idx):05d}.png"


def load_image(hq_idx, device="cpu"):
    """One CelebA-HQ image → 1x3x256x256 in [-1, 1] (same as dfrap_api.load_source on these 256-px PNGs)."""
    return compression.from_uint8(np.asarray(Image.open(image_path(hq_idx)).convert("RGB")), device)


def image_table(demographics_table=None):
    """One row per image: hq_idx, identity, male, young, ethnicity (identity-level labels), group.
    Identities without an ethnicity label (dropped by demographics.py) are excluded."""
    per_image = demographics.load_demographics() if demographics_table is None else demographics_table
    per_image = per_image.dropna(subset=["ethnicity"])
    by_identity = per_image.groupby("identity")
    identity_labels = pd.DataFrame({
        "male": (by_identity.male.mean() >= 0.5).astype(int),     # majority vote, tie → 1
        "young": (by_identity.young.mean() >= 0.5).astype(int),
        "ethnicity": by_identity.ethnicity.first(),
        "n_images": by_identity.size(),
    })
    images = per_image[["hq_idx", "identity"]].join(identity_labels, on="identity")
    images["group"] = group_name(images.male, images.young, images.ethnicity)
    return images.sort_values("hq_idx").reset_index(drop=True)


def group_name(male, young, ethnicity):
    """Readable group label, e.g. 'female / young / Asian'."""
    return [f"{'male' if is_male == 1 else 'female'} / {'young' if is_young == 1 else 'not young'} / {group}"
            for is_male, is_young, group in zip(male, young, ethnicity)]


def make_splits(images, n_test=500, n_validation=300, seed=0):
    """identity → split ('test', 'validation', 'train'), at random (not stratified)."""
    identities = np.array(sorted(images.identity.unique()))
    shuffled = np.random.RandomState(seed).permutation(identities)
    split = np.array(["train"] * len(shuffled), dtype=object)
    split[:n_test] = "test"
    split[n_test:n_test + n_validation] = "validation"
    return pd.DataFrame({"identity": shuffled, "split": split}).sort_values("identity").reset_index(drop=True)


def with_split(images, splits):
    """images + their identity's split."""
    return images.merge(splits, on="identity", how="inner")


def choose_sources(images, splits, seed=0):
    """One random photo per test identity → source_hq, source_identity, male, young, ethnicity, group."""
    test_images = with_split(images, splits).query("split == 'test'")
    rng = np.random.RandomState(seed)
    rows = []
    for identity, photos in test_images.groupby("identity"):
        photo = photos.iloc[rng.randint(len(photos))]
        rows.append(dict(source_hq=int(photo.hq_idx), source_identity=int(identity), male=photo.male,
                         young=photo.young, ethnicity=photo.ethnicity, group=photo.group))
    return pd.DataFrame(rows).sort_values("source_hq").reset_index(drop=True)


def make_pairs(sources, images, splits, n_targets=5, min_group_images=10, seed=0):
    """One row per (source, target): t_sh first, then `n_targets` matched targets of distinct other test identities.

    Targets are drawn uniformly over *identities* (then one random photo of each), so people with many photos don't
    dominate. Columns: source_hq, source_identity, target ('t_sh' or 'hq' + 5-digit hq index), target_hq (-1 for t_sh),
    target_identity (-1 for t_sh), seen (target == t_sh), match_level."""
    test_images = with_split(images, splits).query("split == 'test'")
    rng = np.random.RandomState(seed)
    rows = []
    for source in sources.itertuples():
        rows.append(dict(source_hq=source.source_hq, source_identity=source.source_identity, target=T_SH_NAME,
                         target_hq=-1, target_identity=-1, seen=True, match_level=SHIELD_TARGET))
        others = test_images[test_images.identity != source.source_identity]
        same_group = others[(others.male == source.male) & (others.young == source.young)
                            & (others.ethnicity == source.ethnicity)]
        if len(same_group) >= min_group_images and same_group.identity.nunique() >= n_targets:
            candidates, match_level = same_group, FULL_MATCH
        else:
            candidates = others[(others.male == source.male) & (others.young == source.young)]
            match_level = FALLBACK_MATCH
            if candidates.identity.nunique() < n_targets:
                raise ValueError(f"source {source.source_hq}: fewer than {n_targets} identities even on gender+age")
        chosen_identities = rng.choice(sorted(candidates.identity.unique()), size=n_targets, replace=False)
        for identity in chosen_identities:
            photos = sorted(candidates.hq_idx[candidates.identity == identity])
            target_hq = int(photos[rng.randint(len(photos))])
            rows.append(dict(source_hq=source.source_hq, source_identity=source.source_identity,
                             target=f"hq{target_hq:05d}", target_hq=target_hq, target_identity=int(identity),
                             seen=False, match_level=match_level))
    return pd.DataFrame(rows)


def check_pairs(pair_table, images, splits, n_targets=5):
    """Assert the invariants of the pair table; returns a short summary dict."""
    labels = images.set_index("hq_idx")
    split_of = splits.set_index("identity").split
    unseen = pair_table[~pair_table.seen]
    assert (pair_table.groupby("source_hq").seen.sum() == 1).all(), "each source has exactly one t_sh pair"
    assert (unseen.groupby("source_hq").target_identity.nunique() == n_targets).all(), "distinct target identities"
    assert (unseen.target_identity != unseen.source_identity).all(), "a target is never the source's identity"
    assert split_of[pair_table.source_identity].eq("test").all(), "sources come from the test split"
    assert split_of[unseen.target_identity].eq("test").all(), "targets come from the test split"
    assert pair_table.groupby("source_identity").source_hq.nunique().eq(1).all(), "one source photo per identity"
    source_labels, target_labels = labels.loc[unseen.source_hq], labels.loc[unseen.target_hq]
    same = lambda column: source_labels[column].values == target_labels[column].values
    assert (same("male") & same("young")).all(), "targets always share gender and age"
    full = (unseen.match_level == FULL_MATCH).values
    assert same("ethnicity")[full].all(), "fully matched targets share ethnicity"
    return dict(sources=pair_table.source_hq.nunique(), pairs=len(pair_table), unseen_pairs=len(unseen),
                sources_on_fallback=int(unseen[~full].source_hq.nunique()),
                fallback_targets_with_same_ethnicity=int(same("ethnicity")[~full].sum()),
                fallback_targets=int((~full).sum()))
