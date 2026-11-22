"""Final ethnicity label per identity, used for demographically matched pairs (PROJECT.md §4.2).

`data/celebahq_256/_demographics.csv` (scripts/annotate_demographics.py) holds the raw FairFace output: per identity a
4-class label `race4_id` and a 7-class label `race7_id`, and `race4_ok = 0` where they conflict. This module turns it
into one `ethnicity` per identity, from rules set by inspecting identities by (race4_id, race7_id) cell in
notebooks/02_demographic_labels.ipynb:
  1. a rule in RESOLVE for the cell                       → that rule (None = dropped)
  2. else race4_ok = 1 (the two models agree)             → race4_id
  3. else a conflict involving White (either model)       → White (both models are most reliable on White faces)
  4. else                                                 → error: the cell needs a rule

Groups: White, Black, Asian, Indian (FairFace 4-class) + Hispanic (from race4 Asian ∧ race7 Latino_Hispanic, where the
4-class model has no Hispanic class to choose).

    import demographics
    df = demographics.load_demographics()     # _demographics.csv + `ethnicity` (NaN = dropped)
    demographics.cells(df)                    # every (race4_id, race7_id) cell: size, reviewed or not, outcome
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data" / "celebahq_256" / "_demographics.csv"
GROUPS = ["White", "Black", "Asian", "Indian", "Hispanic"]

# 7-class → 4-class where a counterpart exists (Latino_Hispanic, Middle Eastern have none); cells where race4_id equals
# this mapping are "agree" cells and need no review
RACE7_TO_4 = {"White": "White", "Black": "Black", "Indian": "Indian", "East Asian": "Asian", "Southeast Asian": "Asian"}

# (race4_id, race7_id) → ethnicity. None = drop (ambiguous on inspection)
RESOLVE = {
    ("Asian", "Latino_Hispanic"): "Hispanic",
    ("Asian", "Indian"): "Indian",
    ("Asian", "Black"): None,
    ("Asian", "Middle Eastern"): None,
    ("Black", "East Asian"): "White",
    ("Black", "Indian"): "Black",
    ("Black", "Southeast Asian"): "Black",
    ("Indian", "East Asian"): "Indian",
    ("Indian", "Black"): None,
    ("Indian", "Southeast Asian"): None,
    # non-conflict cells (race4_ok = 1), changed on review
    ("Black", "Latino_Hispanic"): "Hispanic",
    ("Black", "Middle Eastern"): "White",
    ("Indian", "Latino_Hispanic"): "Hispanic",
    ("Indian", "Middle Eastern"): None,
}

# Cells inspected by hand → date. Add a cell here once reviewed (with a RESOLVE rule if its outcome should change).
REVIEWED = {
    **{c: "2026-11-22" for c in RESOLVE},
    **{c: "2026-11-22" for c in [("Asian", "White"), ("Black", "White"), ("Indian", "White"),
                                 ("White", "Black"), ("White", "East Asian"), ("White", "Indian"),
                                 ("White", "Southeast Asian"),
                                 ("White", "Latino_Hispanic"), ("White", "Middle Eastern")]},   # kept White
}


def resolve(race4_id, race7_id, race4_ok):
    """Ethnicity of one identity, or None if dropped. Raises on a conflict no rule covers (e.g. after regenerating)."""
    if (race4_id, race7_id) in RESOLVE:
        return RESOLVE[(race4_id, race7_id)]
    if race4_ok:
        return race4_id
    if "White" in (race4_id, race7_id):
        return "White"
    raise ValueError(f"no rule for conflict race4_id={race4_id!r}, race7_id={race7_id!r}: add one to RESOLVE")


def load_demographics(path=CSV):
    """The demographics CSV (one row per image) + `ethnicity`, the final per-identity label (NaN = dropped)."""
    df = pd.read_csv(path)
    ids = df.drop_duplicates("identity")
    eth = {r.identity: resolve(r.race4_id, r.race7_id, r.race4_ok) for r in ids.itertuples()}
    df["ethnicity"] = df.identity.map(eth)
    return df


def status(race4_id, race7_id):
    """'agree' (models agree, nothing to review), 'reviewed' (in REVIEWED) or 'to review'."""
    if RACE7_TO_4.get(race7_id) == race4_id:
        return "agree"
    return "reviewed" if (race4_id, race7_id) in REVIEWED else "to review"


def cells(df):
    """One row per (race4_id, race7_id) cell: identities, images, conflict (race4_ok = 0), status, outcome."""
    ids = df.drop_duplicates("identity")
    out = (ids.groupby(["race4_id", "race7_id"])
              .agg(identities=("identity", "size"), conflict=("race4_ok", lambda s: int((s == 0).all())),
                   outcome=("ethnicity", lambda s: s.fillna("drop").iloc[0]))
              .reset_index())
    out["images"] = out.merge(df.groupby(["race4_id", "race7_id"]).size().rename("n").reset_index(), how="left").n
    out["status"] = [status(a, b) for a, b in zip(out.race4_id, out.race7_id)]
    out["reviewed_on"] = [REVIEWED.get((a, b), "") for a, b in zip(out.race4_id, out.race7_id)]
    order = {"to review": 0, "reviewed": 1, "agree": 2}
    return (out.sort_values(["status", "race4_id", "race7_id"], key=lambda c: c.map(order) if c.name == "status" else c)
               [["race4_id", "race7_id", "status", "reviewed_on", "conflict", "identities", "images", "outcome"]]
               .reset_index(drop=True))
