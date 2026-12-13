"""RQ2 phase 3, step 3: evaluate the purifier on the TEST pairs (conditions C1, C3–C7; src/purifier/evaluate.py).
Run once, after training, as a Slurm job (slurm/rq2_eval.sbatch). Resumable: re-run the same command to continue.

    python scripts/rq2_eval.py --untrained --limit 5 --out results/rq2_check
        # wiring check, minutes: untrained purifier = identity → purifier rows must equal none rows,
        # and none rows must match RQ1 (also tells whether this GPU/environment reproduces RQ1)
    python scripts/rq2_eval.py                                     # full run with runs/rq2/A_main/best.pt
    python scripts/rq2_eval.py --checkpoint runs/rq2/A_id05/best.pt --out results/rq2_A_id05

Needs: RQ1's shields in data/rq1/shields/ (PGD, DF-RAP, PGD-EOT), configs/pairs.csv, configs/rq1.json, and
(unless --untrained) a trained checkpoint.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import pandas as pd                           # noqa: E402
import dfrap_api as api                       # noqa: E402
import metrics                                # noqa: E402
from purifier import evaluate                 # noqa: E402
from purifier.config import qualities as parse_qualities   # noqa: E402
from purifier.model import ResidualUNet, load_purifier     # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", default=str(ROOT / "runs" / "rq2" / "A_main" / "best.pt"))
    parser.add_argument("--untrained", action="store_true", help="identity purifier (wiring check)")
    parser.add_argument("--limit", type=int, help="only the first N test sources (trial run)")
    parser.add_argument("--out", default=str(evaluate.OUT_DIR), help="output folder for the two CSVs")
    args = parser.parse_args()

    missing = [s for s in ("PGD", "DF-RAP", "PGD-EOT") if not (evaluate.RQ1_SHIELD_DIR / s).is_dir()]
    if missing:
        sys.exit(f"RQ1 shields missing in {evaluate.RQ1_SHIELD_DIR} for {missing}: copy data/rq1/shields/ from the "
                 "account that ran notebook 03, or regenerate them with rq1.generate_shields")

    if args.untrained:
        net = ResidualUNet(base=64, levels=4).to(api.DEVICE).eval()
        print("purifier: UNTRAINED (identity) — wiring check, not a result", flush=True)
    else:
        net = load_purifier(args.checkpoint, api.DEVICE)
        print(f"purifier: {args.checkpoint}", flush=True)

    qualities = parse_qualities(json.loads((ROOT / "configs" / "rq1.json").read_text())["qualities"])
    pair_table = pd.read_csv(ROOT / "configs" / "pairs.csv", dtype={"target": str})
    sources = sorted(pair_table.source_hq.unique())[:args.limit or None]
    pair_table = pair_table[pair_table.source_hq.isin(sources)]

    simG = api.load_simswap()
    judges = {"FN": metrics.facenet_embedder(api.DEVICE),
              "ADA": metrics.adaface_embedder(api.DEVICE),
              "AF": metrics.arcface_embedder(simG)}
    print(f"device {api.DEVICE}; {len(sources)} test sources, {len(pair_table)} pairs, "
          f"{len(evaluate.METHODS)} combinations × {len(qualities)} qualities; output {args.out}", flush=True)
    evaluate.run(pair_table, net, judges, simG, qualities, out_dir=args.out)

    scores_csv = Path(args.out) / "eval_scores.csv"
    if evaluate.RQ1_SCORES.exists():
        evaluate.check_against_rq1(scores_csv)
    print("done", flush=True)


if __name__ == "__main__":
    main()
