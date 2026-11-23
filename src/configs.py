"""Write-once config files (PROJECT.md §8.6): splits, pairs, τ and RQ1 constants are fixed *before* the experiments.

The first call builds the content and writes it; every later call only reads the file, so nothing is silently
regenerated (delete the file by hand to rebuild it on purpose). All functions take a path, so a test run can point
them at a scratch folder instead of `configs/`.

    splits = configs.load_or_make_csv(CONFIG_DIR / "splits.csv", lambda: pairs.make_splits(...))
    tau = configs.load_or_make_json(CONFIG_DIR / "tau.json", lambda: calibration.tau_config(...))

Formats: CSV for tables, JSON for small dicts (PyYAML is not in the `dfrap` env, hence `tau.json`, not `tau.yaml`).
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs"


def load_or_make_csv(path, build):
    """Read `path` if it exists, else `build()` a DataFrame, write it to `path` and return it."""
    path = Path(path)
    if path.exists():
        print(f"read {path} (fixed; delete it to rebuild)")
        return pd.read_csv(path)
    table = build()
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    print(f"wrote {path}")
    return table


def load_or_make_json(path, build):
    """Read `path` if it exists, else `build()` a JSON-serialisable dict, write it to `path` and return it."""
    path = Path(path)
    if path.exists():
        print(f"read {path} (fixed; delete it to rebuild)")
        return json.loads(path.read_text())
    content = build()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=2) + "\n")
    print(f"wrote {path}")
    return content
