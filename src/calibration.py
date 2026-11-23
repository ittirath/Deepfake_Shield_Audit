"""Face-verification threshold τ and impostor floor s_imp per judge (PROJECT.md §3.6, §4.4), from clean images of
**training** identities only (the test set is never touched).

  * genuine pairs  : every pair of two photos of the same person (→ TAR at τ, sanity check)
  * matched impostors : pairs of photos of different people from the SAME (gender, age, ethnicity) group, the hard
    case a judge must tell apart (similar-looking strangers). Sampled uniformly over all such pairs, pooled over groups
    → one τ per judge.
  * random impostors : pairs of different people, any group (sensitivity check only)

    τ = 99.9th percentile of matched-impostor scores (FAR = 1e-3);  s_imp = their mean (PI′ floor)

    embeddings = calibration.embed_images(judges, hq_list, device, cache=path)   # judge → N×512, L2-normalised
    table, scores = calibration.calibrate(embeddings, identities, groups, far=1e-3)
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import pairs


def embed_images(judges, hq_indices, device, batch_size=64, cache=None):
    """Embed CelebA-HQ images with every judge (each PNG loaded once). Returns {judge: N×512 float32 array},
    L2-normalised, rows in the order of `hq_indices`. If `cache` (.npz) holds the same images, it is read instead."""
    hq_indices = np.asarray(hq_indices, dtype=int)
    if cache is not None and Path(cache).exists():
        stored = np.load(cache)
        if np.array_equal(stored["hq_idx"], hq_indices) and all(judge in stored for judge in judges):
            print(f"read embeddings from {cache}")
            return {judge: stored[judge] for judge in judges}
    chunks = {judge: [] for judge in judges}
    for start in range(0, len(hq_indices), batch_size):
        images = torch.cat([pairs.load_image(hq, device) for hq in hq_indices[start:start + batch_size]])
        for judge, embed in judges.items():
            chunks[judge].append(F.normalize(embed(images)).float().cpu().numpy())
        if (start // batch_size) % 50 == 0:
            print(f"  embedded {start + len(images)} / {len(hq_indices)} images")
    embeddings = {judge: np.concatenate(parts) for judge, parts in chunks.items()}
    if cache is not None:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, hq_idx=hq_indices, **embeddings)
        print(f"wrote {cache}")
    return embeddings


def genuine_pairs(identities):
    """(first, second) row indices of every pair of two photos of the same identity."""
    identities = np.asarray(identities)
    first, second = [], []
    for rows in pd.Series(np.arange(len(identities))).groupby(identities).groups.values():
        rows = np.asarray(rows)
        upper_i, upper_j = np.triu_indices(len(rows), k=1)
        first.append(rows[upper_i])
        second.append(rows[upper_j])
    return np.concatenate(first), np.concatenate(second)


def impostor_pairs(identities, groups=None, n_pairs=1_000_000, seed=0):
    """(first, second) row indices of `n_pairs` random pairs of photos of *different* identities, drawn with
    replacement. With `groups`, both photos come from the same group, and each group gets a share of the draws
    proportional to its number of photo pairs (n_g²), i.e. uniform over all matched pairs."""
    identities = np.asarray(identities)
    groups = np.zeros(len(identities), dtype=int) if groups is None else pd.factorize(np.asarray(groups))[0]
    rng = np.random.RandomState(seed)
    rows_of_group = [np.flatnonzero(groups == group) for group in range(groups.max() + 1)]
    group_sizes = np.array([len(rows) for rows in rows_of_group], dtype=float)
    first, second, found = [], [], 0
    while found < n_pairs:
        draws_per_group = rng.multinomial(int((n_pairs - found) * 1.1) + 100, group_sizes ** 2 / (group_sizes ** 2).sum())
        for rows, draws in zip(rows_of_group, draws_per_group):
            if draws == 0 or len(rows) < 2:
                continue
            row_i, row_j = rows[rng.randint(len(rows), size=draws)], rows[rng.randint(len(rows), size=draws)]
            keep = identities[row_i] != identities[row_j]
            first.append(row_i[keep])
            second.append(row_j[keep])
            found += keep.sum()
    first, second = np.concatenate(first), np.concatenate(second)
    order = rng.permutation(len(first))[:n_pairs]     # drop the surplus without favouring any group
    return first[order], second[order]


def pair_scores(embedding, first, second, chunk=200_000):
    """Cosine similarity of rows first[k] and second[k] of an L2-normalised embedding matrix."""
    return np.concatenate([np.einsum("ij,ij->i", embedding[first[start:start + chunk]],
                                     embedding[second[start:start + chunk]])
                           for start in range(0, len(first), chunk)])


def calibrate(embeddings, identities, groups, far=1e-3, n_impostor_pairs=1_000_000, seed=0):
    """Per judge: τ at the given FAR and s_imp from matched impostors (main) and random impostors (sensitivity),
    TAR at each τ, genuine mean. Returns (table indexed by judge, {judge: {"genuine", "matched", "random": scores}})."""
    genuine = genuine_pairs(identities)
    matched = impostor_pairs(identities, groups, n_impostor_pairs, seed)
    random = impostor_pairs(identities, None, n_impostor_pairs, seed + 1)
    rows, scores = [], {}
    for judge, embedding in embeddings.items():
        scores[judge] = {kind: pair_scores(embedding, *index_pairs)
                         for kind, index_pairs in [("genuine", genuine), ("matched", matched), ("random", random)]}
        row = dict(judge=judge, genuine_mean=scores[judge]["genuine"].mean())
        for kind in ["matched", "random"]:
            tau = float(np.quantile(scores[judge][kind], 1 - far))
            row.update({f"tau_{kind}": tau, f"s_imp_{kind}": scores[judge][kind].mean(),
                        f"TAR_{kind}": (scores[judge]["genuine"] >= tau).mean()})
        row.update(d_prime=(row["genuine_mean"] - row["s_imp_matched"])
                   / np.sqrt((scores[judge]["genuine"].var() + scores[judge]["matched"].var()) / 2),
                   n_genuine=len(genuine[0]), n_matched_impostor=len(matched[0]), n_random_impostor=len(random[0]),
                   n_images=len(identities), n_identities=len(np.unique(identities)))
        rows.append(row)
    return pd.DataFrame(rows).set_index("judge"), scores


def tau_config(table, far, notes=""):
    """The calibration table as the JSON written to configs/tau.json (plain floats/ints)."""
    content = {"far": far, "notes": notes}
    for judge, row in table.iterrows():
        content[judge] = {key: (int(value) if key.startswith("n_") else round(float(value), 6))
                          for key, value in row.items()}
    return content
