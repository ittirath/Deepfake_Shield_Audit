"""Resumable purifier training + validation PI′ (PROJECT.md §4.7). Everything a run produces lives in one folder:

    runs/{run_name}/config.json    hyper-parameters (written once, checked on resume)
                    train_log.csv  one row every `log_every` steps: loss parts, share of clean inputs
                    val_log.csv    one row per epoch: PI′_FN per q and overall, clean damage
                    last.pt        latest weights + optimiser (resume point)
                    best.pt        lowest validation PI′_FN (FaceNet: the main, independent judge)

    validate = Validator(val_pairs, simG, fn, shield_dir, s_imp=tau["FN"]["s_imp_matched"])
    train(run_dir, config, dataset, validate, simG, device)       # re-running the cell resumes after a kill

Validation (on validation identities, never test):
  PI′_FN(q)    = (s̄_cl − s̄_pu) / (s̄_cl − s̄_imp), s_pu = FN cos(SimSwap(P(J_q(x+δ)), t), x)
                 → what is left of the protection after purification; the purifier wants it low (0 = shield removed)
  clean damage = 1 − mean FN cos(SimSwap(P(J_q(x)), t), SimSwap(J_q(x), t))   (C6: should stay ≈ 0)
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import compression
import dfrap_api as api
import rq1
from purifier.losses import PurifierLoss
from purifier.model import ResidualUNet, as_purifier, n_parameters, save_checkpoint

DEFAULT_CONFIG = dict(base=64, levels=4, batch_size=8, lr=2e-4, epochs=30, weights=dict(l1=1.0, lpips=0.5, identity=0.25),
                      p_clean=0.2, num_workers=4, seed=0, log_every=50, amp=False)


class Validator:
    """Fixed validation set: inputs J_q(x) and J_q(x+δ), clean swaps and source embeddings are computed once;
    each call only purifies (one image per (source, q), target-independent) and swaps."""

    def __init__(self, val_pairs, simG, judge, shield_dir, s_imp, shield="DF-RAP", qualities=(92, 85, 70), batch_size=16):
        self.pairs, self.simG, self.judge, self.s_imp = val_pairs, simG, judge, s_imp
        self.qualities, self.batch_size = list(qualities), batch_size
        self.sources = sorted(val_pairs.source_hq.unique())
        keys = [(hq, q) for hq in self.sources for q in self.qualities]
        self.keys = {key: index for index, key in enumerate(keys)}
        self.clean_inputs = torch.cat([compression.jpeg(rq1.load_condition("clean", hq, shield_dir, "cpu"), q) for hq, q in keys])
        self.shield_inputs = torch.cat([compression.jpeg(rq1.load_condition(shield, hq, shield_dir, "cpu"), q) for hq, q in keys])
        self.source_embedding = {hq: judge(rq1.load_condition("clean", hq, shield_dir)) for hq in self.sources}
        self.targets = {t: rq1.load_target(t) for t in val_pairs.target_hq.unique()}
        self.clean_swap_embedding = self._swap_embeddings(self.clean_inputs)
        self.unpurified = self._summary(self._swap_embeddings(self.shield_inputs), self.clean_swap_embedding)

    def _swap_embeddings(self, inputs):
        """{(pair index, q): judge embedding of SimSwap(inputs[source, q], target)}."""
        out = {}
        for pair_index, pair in enumerate(self.pairs.itertuples()):
            rows = [self.keys[(pair.source_hq, q)] for q in self.qualities]
            batch = inputs[rows].to(api.DEVICE)
            swaps = api.swap(batch, self.targets[pair.target_hq].expand(len(batch), -1, -1, -1), self.simG)
            embedding = self.judge(swaps)
            for i, q in enumerate(self.qualities):
                out[(pair_index, q)] = embedding[i:i + 1]
        return out

    def _summary(self, embeddings, reference):
        """PI′ per q and overall from swap embeddings; also the clean-swap mean s̄_cl."""
        result = {}
        all_cl, all_sh = [], []
        for q in self.qualities:
            s_cl, s_sh = [], []
            for pair_index, pair in enumerate(self.pairs.itertuples()):
                source = self.source_embedding[pair.source_hq]
                s_cl.append(torch.nn.functional.cosine_similarity(reference[(pair_index, q)], source).item())
                s_sh.append(torch.nn.functional.cosine_similarity(embeddings[(pair_index, q)], source).item())
            result[f"PI_q{q}"] = (np.mean(s_cl) - np.mean(s_sh)) / (np.mean(s_cl) - self.s_imp)
            all_cl += s_cl
            all_sh += s_sh
        result["PI"] = (np.mean(all_cl) - np.mean(all_sh)) / (np.mean(all_cl) - self.s_imp)
        return result

    def __call__(self, net):
        purify = as_purifier(net, self.batch_size)
        to_png8 = lambda x: torch.cat([compression.png8(x[i:i + 1]) for i in range(len(x))])
        purified_shield = to_png8(purify(self.shield_inputs.to(api.DEVICE))).cpu()
        purified_clean = to_png8(purify(self.clean_inputs.to(api.DEVICE))).cpu()
        result = self._summary(self._swap_embeddings(purified_shield), self.clean_swap_embedding)
        clean_embeddings = self._swap_embeddings(purified_clean)
        result["clean_damage"] = 1 - np.mean([torch.nn.functional.cosine_similarity(clean_embeddings[key],
                                                                                    self.clean_swap_embedding[key]).item()
                                              for key in clean_embeddings])
        net.train()
        return result


def _append_csv(path, rows):
    pd.DataFrame(rows).to_csv(path, mode="a", header=not Path(path).exists(), index=False)


def _check_config(run_dir, config):
    path = Path(run_dir) / "config.json"
    if path.exists():
        stored = json.loads(path.read_text())
        changed = {k: (stored.get(k), v) for k, v in config.items() if k != "num_workers" and stored.get(k) != v}
        if changed:
            raise ValueError(f"{path} differs from this config {changed}: use a new run name, or delete the run")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(config, indent=2) + "\n")


def train(run_dir, config, dataset, validate, simG, device):
    """Train (or resume) the purifier described by `config` (see DEFAULT_CONFIG) on `dataset`. Returns the net
    with the best validation weights loaded."""
    from purifier.data import worker_init
    run_dir = Path(run_dir)
    config = {**DEFAULT_CONFIG, **config}
    _check_config(run_dir, config)
    torch.manual_seed(config["seed"])
    np.random.seed(config["seed"])

    net = ResidualUNet(config["base"], config["levels"]).to(device)
    loss_fn = PurifierLoss(simG, device, **config["weights"])
    optimizer = torch.optim.Adam(net.parameters(), lr=config["lr"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["epochs"])
    scaler = torch.cuda.amp.GradScaler(enabled=config["amp"])
    start_epoch, best, step = 0, float("inf"), 0
    if (run_dir / "last.pt").exists():
        state = torch.load(str(run_dir / "last.pt"), map_location="cpu")
        net.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start_epoch, best, step = state["epoch"] + 1, state["best"], state["step"]
        print(f"resumed after epoch {state['epoch']} (best val PI′_FN {best:.3f})")
    else:
        print(f"new run, {n_parameters(net) / 1e6:.1f} M parameters")
    loader = torch.utils.data.DataLoader(dataset, batch_size=config["batch_size"], shuffle=True, drop_last=True,
                                         num_workers=config["num_workers"], worker_init_fn=worker_init,
                                         pin_memory=(str(device) != "cpu"), persistent_workers=config["num_workers"] > 0)
    if start_epoch == 0 and not (run_dir / "val_log.csv").exists():
        _append_csv(run_dir / "val_log.csv", [dict(epoch=-1, **validate(net))])   # identity purifier = reference

    for epoch in range(start_epoch, config["epochs"]):
        net.train()
        started, window = time.time(), []
        for x_tilde, x, quality, is_clean in loader:
            x_tilde, x = x_tilde.to(device, non_blocking=True), x.to(device, non_blocking=True)
            with torch.cuda.amp.autocast(enabled=config["amp"]):
                total, parts = loss_fn(net(x_tilde), x)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(total).backward()
            scaler.step(optimizer)
            scaler.update()
            step += 1
            window.append(dict(total=total.item(), **parts, clean_share=is_clean.float().mean().item()))
            if step % config["log_every"] == 0:
                _append_csv(run_dir / "train_log.csv",
                            [dict(epoch=epoch, step=step, lr=scheduler.get_last_lr()[0], **pd.DataFrame(window).mean())])
                window = []
        scheduler.step()
        result = validate(net)
        _append_csv(run_dir / "val_log.csv", [dict(epoch=epoch, **result)])
        if result["PI"] < best:
            best = result["PI"]
            save_checkpoint(run_dir / "best.pt", net, epoch=epoch, val=result)
        save_checkpoint(run_dir / "last.pt", net, optimizer, scheduler, epoch=epoch, best=best, step=step)
        print(f"epoch {epoch}: {(time.time() - started) / 60:.1f} min, val PI′_FN {result['PI']:.3f} "
              f"(best {best:.3f}), clean damage {result['clean_damage']:.3f}")

    from purifier.model import load_purifier
    return load_purifier(run_dir / "best.pt", device)
