"""RQ2 phase 3, step 2: train the residual U-Net purifier (setup A) and keep the checkpoint with the lowest validation
PI′ (FaceNet). Run as a Slurm job (slurm/rq2_train.sbatch). Resumable: re-running with the same --run continues from
runs/rq2/{run}/last.pt; a different hyper-parameter set needs a new --run name (checked against config.json).

    python scripts/rq2_train.py                                  # main run "A_main", hyper-parameters of configs/rq2.json
    python scripts/rq2_train.py --run A_id05 --identity 0.5      # λ3 variant for tuning (validation only, never test)
    python scripts/rq2_train.py --run smoke --epochs 1 --limit 200   # quick end-to-end check (~minutes)
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import dfrap_api as api                       # noqa: E402
import metrics                                # noqa: E402
from purifier import config, data, train      # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", default="A_main")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--identity", type=float, help="λ3 (ArcFace identity term)")
    parser.add_argument("--lpips", type=float, help="λ2")
    parser.add_argument("--limit", type=int, help="use only the first N training photos (smoke test)")
    args = parser.parse_args()

    cfg = config.load()
    run_config = json.loads(json.dumps(cfg["train"]))           # deep copy
    run_config.update(p_clean=cfg["p_clean"], seed=cfg["seed"], shield=cfg["shield"], qualities=cfg["qualities"])
    if args.epochs is not None:
        run_config["epochs"] = args.epochs
    for name in ("identity", "lpips"):
        if getattr(args, name) is not None:
            run_config["weights"][name] = getattr(args, name)
    if args.limit:
        run_config["limit"] = args.limit

    train_hqs = config.train_images().hq_idx.tolist()[:args.limit or None]
    dataset = data.PurifierDataset(train_hqs, config.SHIELD_DIR, shields=[cfg["shield"]],
                                   qualities=config.qualities(cfg["qualities"]), p_clean=cfg["p_clean"])
    tau = json.loads((config.CONFIG_DIR / "tau.json").read_text())
    simG = api.load_simswap()
    validate = train.Validator(config.val_pairs(), simG, metrics.facenet_embedder(api.DEVICE), config.SHIELD_DIR,
                               s_imp=config.facenet_floor(tau), shield=cfg["shield"], qualities=cfg["val_qualities"])
    print(f"device {api.DEVICE}; {len(dataset)} training photos; run {args.run}", flush=True)
    print(f"validation before training (identity purifier): {validate.unpurified}", flush=True)
    train.train(config.RUNS_DIR / args.run, run_config, dataset, validate, simG, api.DEVICE)


if __name__ == "__main__":
    main()
