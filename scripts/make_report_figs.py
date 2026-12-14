"""Figures and tables of the report (report/figs/*.pdf, report/tables/*.tex), from the committed RQ1 and RQ2 results.

RQ1: reads results/rq1/swap_scores.csv and configs/tau.json, aggregated with the same functions as
notebooks/03_RQ1.ipynb (src/metrics.py). RQ2: reads results/rq2/eval_{scores,quality}.csv (scripts/rq2_eval.py),
relabelled as notebook 06 does (purifier.evaluate.load_scores), and results/rq2/training/ (the purifier run's logs and
config). Prints every number quoted in the report text, and the checks behind them, so the text can be checked.
The calibration histograms re-score the cached judge embeddings of the training photos
(data/rq1/calibration_embeddings.npz, written by notebook 03) and check that they reproduce configs/tau.json;
if the cache is missing, that figure is skipped.

    conda run -n dfrap python scripts/make_report_figs.py            # plots + tables (CPU, ~1-2 min, 1.5 GB)
    conda run -n dfrap python scripts/make_report_figs.py --swaps    # + the two example swap grids (runs SimSwap)

--swaps needs the saved RQ1 shields (data/rq1/shields/, written by notebook 03), the DF-RAP and AdaFace weights and,
for the RQ2 grid, the purifier checkpoint (runs/rq2/A_main/best.pt, not committed); it runs on CPU if the GPU is
hidden (CUDA_VISIBLE_DEVICES="", ~3 GB). Everything else only needs the CSVs (and, for the double-JPEG check, the
clean photos and RQ1 shields).
"""
import argparse
import gc
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import metrics  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FIGS, TABLES = ROOT / "report" / "figs", ROOT / "report" / "tables"
MAIN = "ADA"                 # main judge: best separation (d′ 4.9) and accepts 96 % of clean swaps (PROJECT.md §12)
JUDGES = ["ADA", "FN", "AF"]
JUDGE_LABELS = {"ADA": "AdaFace (main)", "FN": "FaceNet", "AF": "ArcFace (attacked)"}
QUALITIES = ["none", "95", "92", "90", "85", "80", "70", "50"]
SHIELDS = ["PGD", "DF-RAP", "PGD-EOT"]
CONDITIONS = ["clean"] + SHIELDS
# categorical slots 1-3 of the dataviz skill's validated default palette; markers = secondary encoding (print, CVD)
COLORS = {"PGD": "#257de0", "DF-RAP": "#f47230", "PGD-EOT": "#00b894"}
MARKERS = {"PGD": "o", "DF-RAP": "s", "PGD-EOT": "^"}
INK, INK_2, GRID = "#1d1d1f", "#5f5e5a", "#e6e6e6"
CLEAN_STYLE = dict(color=INK_2, marker="D", ms=3.5, lw=1.4, ls="--")      # the unprotected reference, not a category
RQ1 = json.loads((ROOT / "configs" / "rq1.json").read_text())
TEXT_WIDTH, COLUMN_WIDTH = 6.69, 3.27      # inches: 17 cm text width (a4, 2 cm margins), two columns
PI_BROKEN = RQ1["pi_broken"]
PDF = dict(metadata={"CreationDate": None})  # no timestamp: a figure changes in git only when its content does

plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": INK_2, "axes.labelcolor": INK,
                     "xtick.color": INK_2, "ytick.color": INK_2, "pdf.fonttype": 42, "savefig.bbox": "tight",
                     "savefig.pad_inches": 0.02})


def tidy(ax):
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def load_scores():
    tau = json.loads((ROOT / "configs" / "tau.json").read_text())
    results = pd.read_csv(ROOT / "results" / "rq1" / "swap_scores.csv", dtype={"quality": str, "target": str})
    results["quality"] = pd.Categorical(results.quality, QUALITIES, ordered=True)
    results["shield"] = pd.Categorical(results.shield, CONDITIONS, ordered=True)
    results["target_set"] = np.where(results.seen, "seen", "unseen")
    scores = metrics.long_scores(results, JUDGES)
    scores["judge"] = pd.Categorical(scores.judge, JUDGES, ordered=True)
    return tau, results, scores


def fig_protection(pi):
    """PI′ vs JPEG quality on unseen targets, one panel per judge, 95 % CI bands."""
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH, 1.95), sharey=True)
    x = np.arange(len(QUALITIES))
    for ax, judge in zip(axes, JUDGES):
        ax.axvspan(-0.4, 5.4, color="#f2f2f2", lw=0, zorder=0)          # q = none .. 80: inside the QFs the shields saw
        for shield in SHIELDS:
            cell = pi.loc[(shield, "unseen", slice(None), judge)]
            ax.fill_between(x, cell.ci_low, cell.ci_high, color=COLORS[shield], alpha=0.2, lw=0)
            ax.plot(x, cell.PI, color=COLORS[shield], lw=1.6, marker=MARKERS[shield], ms=4, label=shield)
        ax.axhline(PI_BROKEN, ls="--", color=INK_2, lw=0.8)
        ax.axhline(0, color=INK_2, lw=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels(QUALITIES)
        ax.set_xlabel("JPEG quality of the source")
        ax.set_title(JUDGE_LABELS[judge], color=INK)
        ax.set_ylim(-0.02, 0.75)
        tidy(ax)
    axes[0].set_ylabel("PI′ (unseen targets)")
    axes[0].text(0.0, PI_BROKEN + 0.015, "broken", color=INK_2, fontsize=6.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.tight_layout(w_pad=0.6, rect=(0, 0, 1, 0.9))
    fig.legend(handles, labels, frameon=False, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0))
    fig.savefig(FIGS / "rq1_protection.pdf", **PDF)
    plt.close(fig)


def table_main(pi, stopped, rates):
    """LaTeX rows: PI′ and stopped rate of the main judge on unseen targets, at selected qualities; the clean row holds
    its clean-swap pass rate (the base of the stopped rate)."""
    pi_shown, rate_shown = ["none", "92", "85", "70", "50"], ["92", "85", "70", "50"]
    lines = []
    for shield in ["clean"] + SHIELDS:
        if shield == "clean":
            pi_cells = ["--"] * len(pi_shown)
            rate_cells = [f"{rates.loc[(shield, 'unseen', q, MAIN)].rate:.2f}" for q in rate_shown]
        else:
            pi_cells = [f"{pi.loc[(shield, 'unseen', q, MAIN)].PI:.2f}" for q in pi_shown]
            rate_cells = [f"{stopped.loc[(shield, 'unseen', q, MAIN)].stopped:.2f}" for q in rate_shown]
        name = r"clean$^\ast$" if shield == "clean" else shield
        lines.append(f"{name} & " + " & ".join(pi_cells) + " & " + " & ".join(rate_cells) + r" \\")
    (TABLES / "rq1_main.tex").write_text("% generated by scripts/make_report_figs.py, do not edit\n"
                                         + "\n".join(lines) + "\n")


def table_judges(tau):
    lines = [f"{JUDGE_LABELS[j].split(' (')[0]} & {tau[j]['tau_matched']:.3f} & {tau[j]['s_imp_matched']:.3f} & "
             f"{tau[j]['genuine_mean']:.2f} & {tau[j]['TAR_matched']:.2f} & {tau[j]['d_prime']:.1f} \\\\" for j in JUDGES]
    (TABLES / "judges.tex").write_text("% generated by scripts/make_report_figs.py, do not edit\n"
                                       + "\n".join(lines) + "\n")


def quality_axis(ax, label=True):
    ax.set_xticks(np.arange(len(QUALITIES)))
    ax.set_xticklabels(QUALITIES)
    if label:
        ax.set_xlabel("JPEG quality of the source")


def shared_legend(fig, axes, ncol, top=0.88):
    handles, labels = axes[0].get_legend_handles_labels()
    fig.tight_layout(w_pad=0.6, rect=(0, 0, 1, top))
    fig.legend(handles, labels, frameon=False, loc="upper center", ncol=ncol, bbox_to_anchor=(0.5, 1.0))


def fig_identity_transfer(scores, tau):
    """M1: mean similarity of the swap to the clean source vs q (unseen targets), with each judge's reference levels."""
    means = scores[~scores.seen].groupby(["shield", "quality", "judge"], observed=True).s_to_source.mean()
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH, 2.05))
    x = np.arange(len(QUALITIES))
    for ax, judge in zip(axes, JUDGES):
        ax.plot(x, means.loc[("clean", slice(None), judge)].values, label="no shield", **CLEAN_STYLE)
        for shield in SHIELDS:
            ax.plot(x, means.loc[(shield, slice(None), judge)].values, color=COLORS[shield], lw=1.6,
                    marker=MARKERS[shield], ms=4, label=shield)
        for level, name, style in [(tau[judge]["genuine_mean"], "same person", ":"),
                                   (tau[judge]["tau_matched"], "τ", "-."),
                                   (tau[judge]["s_imp_matched"], "similar stranger", ":")]:
            ax.axhline(level, color=INK_2, lw=0.8, ls=style)
            ax.text(len(QUALITIES) - 0.55, level + 0.012, name, color=INK_2, fontsize=6, ha="right")
        quality_axis(ax)
        ax.set_title(JUDGE_LABELS[judge], color=INK)
        tidy(ax)
    axes[0].set_ylabel("similarity of swap to source")
    shared_legend(fig, axes, ncol=4)
    fig.savefig(FIGS / "rq1_identity.pdf", **PDF)
    plt.close(fig)


def fig_success(rates):
    """Success rate (share of protected swaps rejected at τ) vs q, unseen targets, and the clean-swap pass rate."""
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH, 2.05), sharey=True)
    x = np.arange(len(QUALITIES))
    for ax, judge in zip(axes, JUDGES):
        clean = rates.loc[("clean", "unseen", slice(None), judge)]
        ax.plot(x, clean.rate, label="no shield: share accepted", **CLEAN_STYLE)
        for shield in SHIELDS:
            cell = rates.loc[(shield, "unseen", slice(None), judge)]
            ax.fill_between(x, cell.ci_low, cell.ci_high, color=COLORS[shield], alpha=0.2, lw=0)
            ax.plot(x, cell.rate, color=COLORS[shield], lw=1.6, marker=MARKERS[shield], ms=4,
                    label=f"{shield}: share rejected")
        quality_axis(ax)
        ax.set_ylim(0, 1.02)
        ax.set_title(JUDGE_LABELS[judge], color=INK)
        tidy(ax)
    axes[0].set_ylabel("share of swaps")
    shared_legend(fig, axes, ncol=4)
    fig.savefig(FIGS / "rq1_success.pdf", **PDF)
    plt.close(fig)


def fig_stopped(stopped):
    """Stopped rate ((clean pass − shield pass) / clean pass at τ) vs q, unseen targets, 95 % CI bands."""
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH, 2.05), sharey=True)
    x = np.arange(len(QUALITIES))
    for ax, judge in zip(axes, JUDGES):
        ax.axvspan(-0.4, 5.4, color="#f2f2f2", lw=0, zorder=0)
        for shield in SHIELDS:
            cell = stopped.loc[(shield, "unseen", slice(None), judge)]
            ax.fill_between(x, cell.ci_low, cell.ci_high, color=COLORS[shield], alpha=0.2, lw=0)
            ax.plot(x, cell.stopped, color=COLORS[shield], lw=1.6, marker=MARKERS[shield], ms=4, label=shield)
        ax.axhline(PI_BROKEN, ls="--", color=INK_2, lw=0.8)
        ax.axhline(0, color=INK_2, lw=0.6)
        quality_axis(ax)
        ax.set_ylim(-0.02, 1.02)
        ax.set_title(JUDGE_LABELS[judge], color=INK)
        tidy(ax)
    axes[0].set_ylabel("stopped rate (unseen targets)")
    axes[0].text(0.0, PI_BROKEN + 0.02, "broken", color=INK_2, fontsize=6.5)
    shared_legend(fig, axes, ncol=3)
    fig.savefig(FIGS / "rq1_stopped.pdf", **PDF)
    plt.close(fig)


def dose_table(scores, tau, qualities=("none", "85")):
    """PI′ on unseen targets by quartile of the target's similarity to t_sh (each judge's own embedding)."""
    unseen = scores[(~scores.seen) & scores.quality.isin(qualities)].copy()
    unseen["quality"] = unseen.quality.cat.remove_unused_categories()
    unseen["bin"] = unseen.groupby("judge", observed=True).target_to_tsh.transform(
        lambda similarity: pd.qcut(similarity, 4, labels=False))
    return metrics.protection_table(unseen, {j: tau[j]["s_imp_matched"] for j in JUDGES},
                                    cells=("bin", "quality", "judge"))


def fig_targets(pi, dose):
    """Main judge's PI′: (a) seen target t_sh vs unseen matched targets over q; (b) by similarity of the target to t_sh."""
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.05), gridspec_kw=dict(width_ratios=[1.6, 1]))
    x = np.arange(len(QUALITIES))
    for shield in SHIELDS:
        for target_set, style, fill in [("unseen", "-", COLORS[shield]), ("seen", "--", "white")]:
            cell = pi.loc[(shield, target_set, slice(None), MAIN)]
            axes[0].plot(x, cell.PI, color=COLORS[shield], lw=1.4, ls=style, marker=MARKERS[shield], ms=4,
                         markerfacecolor=fill, label=f"{shield}, {target_set}")
        cell = dose.loc[(shield, slice(None), "85", MAIN)]
        bins = np.arange(4)
        axes[1].errorbar(bins, cell.PI, yerr=[cell.PI - cell.ci_low, cell.ci_high - cell.PI], color=COLORS[shield],
                         lw=1.4, marker=MARKERS[shield], ms=4, capsize=2)
    quality_axis(axes[0])
    axes[0].set_ylabel(f"PI′ ({JUDGE_LABELS[MAIN].split(' (')[0]})")
    axes[0].set_title("(a) seen target $t_{sh}$ vs unseen targets", color=INK)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=COLORS[shield], marker=MARKERS[shield], ms=4, lw=1.4, label=shield)
               for shield in SHIELDS]
    handles += [Line2D([], [], color=INK_2, lw=1.4, label="unseen targets"),
                Line2D([], [], color=INK_2, lw=1.4, ls="--", marker="o", ms=4, markerfacecolor="white",
                       label="seen target $t_{sh}$")]
    axes[1].set_xticks(np.arange(4))
    axes[1].set_xticklabels(["Q1\nleast", "Q2", "Q3", "Q4\nmost"])
    axes[1].set_xlabel("similarity of the unseen target to $t_{sh}$")
    axes[1].set_title("(b) unseen targets, q = 85", color=INK)
    for ax in axes:
        ax.set_ylim(0, 0.75)
        tidy(ax)
    fig.tight_layout(w_pad=1.2, rect=(0, 0, 1, 0.88))
    fig.legend(handles=handles, frameon=False, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.0))
    fig.savefig(FIGS / "rq1_targets.pdf", **PDF)
    plt.close(fig)


def calibration_scores(tau):
    """Genuine / matched / random impostor scores of the training photos, re-scored from the embedding cache with
    the protocol of notebook 03 (same seed, same pairs). Returns None if the cache is missing."""
    cache_path = ROOT / "data" / "rq1" / "calibration_embeddings.npz"
    if not cache_path.exists():
        print(f"skip calibration figure: {cache_path.relative_to(ROOT)} missing (run notebook 03 first)")
        return None
    import calibration
    import pairs
    images = pairs.with_split(pairs.image_table(), pd.read_csv(ROOT / "configs" / "splits.csv"))
    train = images[images.split == "train"].sort_values("hq_idx")
    cache = np.load(cache_path)
    assert np.array_equal(cache["hq_idx"], train.hq_idx.values), "embedding cache does not match the training split"
    table, scores = calibration.calibrate({j: cache[j] for j in JUDGES}, train.identity.values, train.group.values,
                                          RQ1["far"], RQ1["n_impostor_pairs"], RQ1["seed"])
    drift = max(abs(table.loc[j, "tau_matched"] - tau[j]["tau_matched"]) for j in JUDGES)
    assert drift < 1e-5, f"calibration does not reproduce configs/tau.json (max |Δτ| = {drift})"
    print(f"calibration reproduced from the cache (max |Δτ| vs tau.json = {drift:.1e})")
    return scores


def fig_calibration(calibration, tau):
    """Score distributions of genuine pairs and matched / random impostors per judge, with τ."""
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH, 1.95))
    bins = np.linspace(-0.3, 1.0, 131)
    kinds = [("genuine", "same person", INK, "-"), ("matched", "matched impostors", "#e24d8b", "-"),
             ("random", "random impostors", INK_2, ":")]
    for ax, judge in zip(axes, JUDGES):
        for kind, label, color, style in kinds:
            ax.hist(calibration[judge][kind], bins=bins, density=True, histtype="step", lw=1.3, color=color, ls=style,
                    label=label)
        ax.axvline(tau[judge]["tau_matched"], color="#e24d8b", lw=1, ls="-.")
        ax.text(tau[judge]["tau_matched"] + 0.02, ax.get_ylim()[1] * 0.92, f"τ = {tau[judge]['tau_matched']:.3f}",
                color=INK, fontsize=6.5)
        ax.set_xlabel("cosine similarity")
        ax.set_title(f"{JUDGE_LABELS[judge]}: TAR {tau[judge]['TAR_matched']:.2f}, d′ {tau[judge]['d_prime']:.1f}",
                     color=INK)
        ax.set_yticks([])
        tidy(ax)
    axes[0].set_ylabel("density")
    shared_legend(fig, axes, ncol=3)
    fig.savefig(FIGS / "calibration.pdf", **PDF)
    plt.close(fig)


def typical_pair(results, tau):
    """An unseen pair whose clean swap passes the main judge's τ and whose scores at q = 85 (clean, PGD, DF-RAP) are each
    closest to the median over such pairs: a typical example, not a hand-picked one."""
    cell = results[(~results.seen) & (results.quality == "85")]
    wide = cell.pivot_table(index=["source_hq", "target"], columns="shield", values=f"s_to_source_{MAIN}", observed=True)
    wide = wide[wide["clean"] >= tau[MAIN]["tau_matched"]]
    distance = sum(((wide[c] - wide[c].median()) / wide[c].std()).abs() for c in ["clean", "PGD", "DF-RAP"])
    return distance.idxmin()


def fig_swaps(results, tau):
    """Rows = what is fed to SimSwap, columns = input, target / amplified δ, swaps at five JPEG qualities."""
    import compression
    import dfrap_api as api
    import rq1
    source_hq, target = typical_pair(results, tau)
    target_hq = int(target.replace("hq", ""))              # unseen targets are named "hq<index>"
    print(f"swap grid: source hq {source_hq}, target hq {target_hq}")
    shown = [None, 92, 85, 70, 50]
    simG = api.load_simswap()
    swaps = rq1.swaps_for_display(source_hq, target_hq, simG, ROOT / "data" / "rq1" / "shields", shown)
    pair_rows = results[(results.source_hq == source_hq) & (results.target == target)].set_index(["shield", "quality"])
    clean = rq1.load_condition("clean", source_hq, ROOT / "data" / "rq1" / "shields")
    columns = ["input", "target / 10·δ"] + [f"q = {rq1.quality_name(q)}" for q in shown]
    fig, axes = plt.subplots(len(CONDITIONS), len(columns), figsize=(TEXT_WIDTH, 4.35))
    for row, condition in enumerate(CONDITIONS):
        fed = rq1.load_condition(condition, source_hq, ROOT / "data" / "rq1" / "shields")
        axes[row, 0].imshow(compression.to_uint8(fed))
        if condition == "clean":
            axes[row, 1].imshow(compression.to_uint8(rq1.load_target(target_hq) * 2 - 1))
        else:
            axes[row, 1].imshow(compression.to_uint8(((fed - clean) * 10).clamp(-1, 1)))
        for column, quality in enumerate(shown):
            name = rq1.quality_name(quality)
            score = pair_rows.loc[(condition, name)][f"s_to_source_{MAIN}"]
            ax = axes[row, column + 2]
            ax.imshow(swaps[condition, name])
            verdict = "accepted" if score >= tau[MAIN]["tau_matched"] else "rejected"
            ax.set_xlabel(f"{score:.2f} ({verdict})", fontsize=6.5, labelpad=1.5, color=INK)
        axes[row, 0].set_ylabel(condition, fontsize=8, color=INK)
    for ax, title in zip(axes[0], columns):
        ax.set_title(title, fontsize=7.5, color=INK)
    for ax in axes.flat:
        ax.set_xticks([]); ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.tight_layout(h_pad=0.4, w_pad=0.2)
    fig.savefig(FIGS / "rq1_swaps.pdf", dpi=150, **PDF)
    plt.close(fig)


def print_numbers(results, scores, pi, rates, stopped, tau):
    """Every number quoted in the report text, so the text can be checked against the data."""
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", None)
    print("PI′ unseen (95 % CI), by judge:")
    print(pi.xs("unseen", level="target_set").apply(lambda r: f"{r.PI:.2f} [{r.ci_low:.2f},{r.ci_high:.2f}]", axis=1)
          .unstack("quality")[QUALITIES])
    print("breaking points (mildest q with PI′ < 0.1):")
    print(metrics.breaking_points(pi, QUALITIES, PI_BROKEN).unstack("judge"))
    print("success rate / clean pass rate, unseen:")
    print(rates.xs("unseen", level="target_set").rate.unstack("quality")[QUALITIES].round(2))
    print("stopped rate unseen (95 % CI), by judge:")
    print(stopped.xs("unseen", level="target_set")
          .apply(lambda r: f"{r.stopped:.2f} [{r.ci_low:.2f},{r.ci_high:.2f}]", axis=1).unstack("quality")[QUALITIES])
    print("breaking points (mildest q with stopped rate < 0.1):")
    print(metrics.breaking_points(stopped, QUALITIES, PI_BROKEN, value="stopped").unstack("judge"))
    print("lowest value in the sweep (any q, judge, seen or unseen): how far the 0.1 cut could move without "
          "changing a verdict")
    print(pd.DataFrame({"PI′": pi.PI.groupby(level="shield").min(),
                        "stopped": stopped.stopped.groupby(level="shield").min()}).round(3))
    seen = pi.PI.unstack("target_set")
    print("PI′ seen − unseen: min / max over all cells", round((seen.seen - seen.unseen).min(), 3),
          round((seen.seen - seen.unseen).max(), 3))
    dfrap_minus_eot = (pi.xs("PGD-EOT", level="shield").PI - pi.xs("DF-RAP", level="shield").PI).xs("unseen", level=0)
    print("PI′ PGD-EOT − DF-RAP (unseen):"); print(dfrap_minus_eot.unstack("quality")[QUALITIES].round(2))
    dose = dose_table(scores, tau)
    print("PI′ by quartile of similarity(target, t_sh), Q1 = least similar:")
    print(dose.PI.unstack("bin").round(2))
    prior = (results[results.shield != "clean"].assign(dsr=lambda r: r.s_to_source_AF < 0.4)
             .groupby(["shield", "quality"], observed=True).dsr.mean().unstack("quality")[QUALITIES])
    print("DF-RAP's SimSwap defence success rate (ArcFace sim < 0.4), all pairs:"); print(prior.round(2))
    clean_dsr = (results[results.shield == "clean"].s_to_source_AF < 0.4).mean()
    print(f"same rate for clean swaps: {clean_dsr:.3f}")
    print("mean similarity of the unprotected swap to the source, unseen (none .. 50):")
    print(scores[(~scores.seen) & (scores.shield == "clean")].groupby(["judge", "quality"], observed=True)
          .s_to_source.mean().unstack("quality")[QUALITIES].round(3))
    print("match level of unseen pairs (sources):", results[~results.seen].drop_duplicates("source_hq").match_level
          .value_counts().to_dict())


# ── RQ2: purifier and cheap baselines (results/rq2/, written by scripts/rq2_eval.py on the 500 test sources) ────────
RQ2_DIR = ROOT / "results" / "rq2"
RQ2_RUN = ROOT / "runs" / "rq2" / "A_main"         # best.pt (never committed); its logs + config: results/rq2/training/
RQ2_CONFIG = json.loads((ROOT / "configs" / "rq2.json").read_text())
# Labels of purifier.evaluate.load_scores: what is fed to SimSwap ("clean" = the unprotected reference, C1).
STEPS = ["DF-RAP", "DF-RAP + jpeg75", "DF-RAP + gauss", "DF-RAP + median", "DF-RAP + purifier"]   # C3, C5, C4
PURIFIED = ["DF-RAP + purifier", "PGD + purifier", "PGD-EOT + purifier", "clean + purifier"]       # C4, C7, C6
CONDITION_TEX = {"clean": "unprotected, no step", "DF-RAP": "DF-RAP, no step",
                 "DF-RAP + jpeg75": r"\quad + extra JPEG", "DF-RAP + gauss": r"\quad + Gaussian blur",
                 "DF-RAP + median": r"\quad + median filter", "DF-RAP + purifier": r"\quad + purifier",
                 "PGD + purifier": "PGD + purifier", "PGD-EOT + purifier": "PGD-EOT + purifier",
                 "clean + purifier": "unprotected + purifier"}
STEP_LABELS = {"DF-RAP": "DF-RAP, no step", "DF-RAP + jpeg75": "+ extra JPEG (q = 75)",
               "DF-RAP + gauss": "+ Gaussian blur", "DF-RAP + median": "+ median filter",
               "DF-RAP + purifier": "+ purifier"}
# Emphasis: DF-RAP keeps its RQ1 orange, the purifier gets slot 7 (violet; vs orange: CVD ΔE 32, normal-vision ΔE 37,
# validate_palette.js, all pairs), the three cheap baselines are context in greys told apart by marker and fill.
PURIFIER_COLOR = "#6a4ce2"
STEP_STYLE = {"DF-RAP": dict(color=COLORS["DF-RAP"], marker="s", lw=1.6),
              "DF-RAP + jpeg75": dict(color="#9a9892", marker="v", lw=1.1),
              "DF-RAP + gauss": dict(color=INK_2, marker="o", lw=1.1),
              "DF-RAP + median": dict(color=INK_2, marker="X", lw=1.1, ls=(0, (1, 1.2)), markerfacecolor="white"),
              "DF-RAP + purifier": dict(color=PURIFIER_COLOR, marker="P", lw=1.6)}


def number(value, digits=2):
    """LaTeX number: a real minus sign, and no "-0.00"."""
    text = f"{value:.{digits}f}"
    if text.startswith("-"):
        text = text[1:] if float(text) == 0 else "$-$" + text[1:]
    return text


def load_rq2():
    """RQ2 scores in RQ1's long format (one row per pair × input × q × judge), relabelled as notebook 06 does
    (purifier.evaluate.load_scores), with RQ1's target-set and judge labels so the same helpers apply."""
    from purifier import evaluate
    scores = evaluate.load_scores(RQ2_DIR / "eval_scores.csv", quality_order=QUALITIES)
    scores["target_set"] = np.where(scores.seen, "seen", "unseen")
    scores["judge"] = pd.Categorical(scores.judge, JUDGES, ordered=True)
    return scores


def load_rq2_quality():
    """Mean PSNR / SSIM / LPIPS of what is fed to SimSwap vs the clean original, per input and q (PSNR: the
    unprotected photo without compression is identical to the original, so its infinite PSNR is left out)."""
    table = pd.read_csv(RQ2_DIR / "eval_quality.csv", dtype={"quality": str})
    table["condition"] = np.where(table.method == "none", table.shield, table.shield + " + " + table.method)
    table["psnr"] = table.psnr.replace(np.inf, np.nan)
    return table.groupby(["condition", "quality"])[["psnr", "ssim", "lpips"]].mean()


def table_rq2(pi, stopped, quality):
    """Main-text table: main judge, unseen targets; PI′ and stopped rate at q = 92 / 85 / 70, LPIPS at q = 85."""
    shown = ["92", "85", "70"]
    lines = []
    for condition in STEPS + PURIFIED[1:]:
        if condition == PURIFIED[1]:
            lines.append(r"\addlinespace")
        cells = [number(pi.loc[(condition, "unseen", q, MAIN)].PI) for q in shown]
        cells += [number(stopped.loc[(condition, "unseen", q, MAIN)].stopped) for q in shown]
        cells.append(number(quality.loc[(condition, "85")].lpips, 3))
        lines.append(f"{CONDITION_TEX[condition]} & " + " & ".join(cells) + r" \\")
    (TABLES / "rq2_main.tex").write_text("% generated by scripts/make_report_figs.py, do not edit\n"
                                         + "\n".join(lines) + "\n")


def table_rq2_purified(pi):
    """Appendix: PI′ of every purified input, every judge and q (unseen targets)."""
    lines = []
    for k, condition in enumerate(PURIFIED):
        if k:
            lines.append(r"\addlinespace")
        for n, judge in enumerate(JUDGES):
            cells = [number(pi.loc[(condition, "unseen", q, judge)].PI) for q in QUALITIES]
            name = CONDITION_TEX[condition].replace(r"\quad +", "DF-RAP +")          # no indented sub-rows here
            lines.append(f"{name if n == 0 else ''} & {JUDGE_LABELS[judge].split(' (')[0]} & "
                         + " & ".join(cells) + r" \\")
    (TABLES / "rq2_purified.tex").write_text("% generated by scripts/make_report_figs.py, do not edit\n"
                                             + "\n".join(lines) + "\n")


def table_rq2_quality(quality):
    """Appendix: PSNR and LPIPS of what is fed to SimSwap vs the clean original, at five qualities."""
    shown = ["none", "92", "85", "70", "50"]
    lines = []
    for condition in ["clean"] + STEPS + PURIFIED[1:]:
        if condition == PURIFIED[1]:
            lines.append(r"\addlinespace")
        psnr = [quality.loc[(condition, q)].psnr for q in shown]
        cells = ["--" if np.isnan(v) else f"{v:.1f}" for v in psnr]
        cells += [number(quality.loc[(condition, q)].lpips, 3) for q in shown]
        lines.append(f"{CONDITION_TEX[condition]} & " + " & ".join(cells) + r" \\")
    (TABLES / "rq2_quality.tex").write_text("% generated by scripts/make_report_figs.py, do not edit\n"
                                            + "\n".join(lines) + "\n")


def plot_steps(ax, pi, judge):
    """PI′ vs q (unseen targets, 95 % CI bands) of DF-RAP shields after each attacker step."""
    x = np.arange(len(QUALITIES))
    ax.axvspan(-0.4, 5.4, color="#f2f2f2", lw=0, zorder=0)
    for step in STEPS:
        cell = pi.loc[(step, "unseen", slice(None), judge)]
        style = STEP_STYLE[step]
        ax.fill_between(x, cell.ci_low, cell.ci_high, color=style["color"], alpha=0.2, lw=0)
        ax.plot(x, cell.PI, ms=4, label=STEP_LABELS[step], **style)
    ax.axhline(PI_BROKEN, ls="--", color=INK_2, lw=0.8)
    ax.axhline(0, color=INK_2, lw=0.6)
    quality_axis(ax)
    ax.set_ylim(-0.02, 0.75)
    tidy(ax)


def fig_rq2(pi):
    """Main-text figure (one column): main judge's PI′ after each attacker step on DF-RAP shields."""
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH, 2.15))
    plot_steps(ax, pi, MAIN)
    ax.set_ylabel(f"PI′ ({JUDGE_LABELS[MAIN].split(' (')[0]}, unseen targets)")
    ax.text(0.0, PI_BROKEN + 0.015, "broken", color=INK_2, fontsize=6.5)
    handles, labels = ax.get_legend_handles_labels()
    labels = [label.replace(" (q = 75)", "") for label in labels]          # q = 75 is in the caption
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.legend(handles, labels, frameon=False, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0),
               columnspacing=0.9, handlelength=1.9, handletextpad=0.5)
    fig.savefig(FIGS / "rq2_protection.pdf", **PDF)
    plt.close(fig)


def fig_rq2_judges(pi):
    """Appendix: the main-text figure under each judge."""
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH, 2.05), sharey=True)
    for ax, judge in zip(axes, JUDGES):
        plot_steps(ax, pi, judge)
        ax.set_title(JUDGE_LABELS[judge], color=INK)
    axes[0].set_ylabel("PI′ (unseen targets)")
    axes[0].text(0.0, PI_BROKEN + 0.015, "broken", color=INK_2, fontsize=6.5)
    shared_legend(fig, axes, ncol=5)
    fig.savefig(FIGS / "rq2_judges.pdf", **PDF)
    plt.close(fig)


def fig_rq2_training(val_log):
    """Appendix: the validation criterion during training (FaceNet PI′ on 100 validation sources, pooled over
    q = 92 / 85 / 70; epoch −1 = before training, when the purifier is the identity) and the damage to clean inputs."""
    best = val_log.loc[val_log.PI.idxmin()]
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 1.95))
    style = dict(color=PURIFIER_COLOR, lw=1.4, marker="o", ms=3)
    axes[0].plot(val_log.epoch, val_log.PI, **style)
    axes[0].set_yscale("log")
    axes[0].axhline(PI_BROKEN, ls="--", color=INK_2, lw=0.8)
    axes[0].text(29, PI_BROKEN * 1.15, "broken", color=INK_2, fontsize=6.5, ha="right")
    axes[0].set_ylabel("validation PI′ (FaceNet)")
    axes[0].set_title("(a) protection left on validation photos", color=INK)
    axes[1].plot(val_log.epoch, val_log.clean_damage, **style)
    axes[1].set_ylim(0, None)
    axes[1].set_ylabel("1 − cos (FaceNet)")
    axes[1].set_title("(b) change to swaps from unprotected photos", color=INK)
    # label the kept checkpoint where the curve leaves room: left of it in (a), above it in (b)
    for ax, value, text_at in [(axes[0], best.PI, (17, best.PI)), (axes[1], best.clean_damage, (24, 0.0085))]:
        ax.plot([best.epoch], [value], marker="o", ms=7, markerfacecolor="none", markeredgecolor=INK, lw=0)
        ax.annotate(f"kept: epoch {int(best.epoch)}", (best.epoch, value), xytext=text_at, ha="right", va="center",
                    fontsize=6.5, color=INK, arrowprops=dict(arrowstyle="->", color=INK_2, lw=0.8, shrinkB=4))
        ax.set_xlabel("epoch (−1 = before training)")
        ax.set_xlim(-1.8, 30)
        tidy(ax)
    fig.tight_layout(w_pad=1.5)
    fig.savefig(FIGS / "rq2_training.pdf", **PDF)
    plt.close(fig)


def typical_rq2_pair(raw, tau):
    """Like typical_pair: an unseen pair whose unprotected swap passes the main judge and whose scores at q = 85
    (unprotected, DF-RAP, DF-RAP + purifier) are jointly closest to their medians over such pairs."""
    cell = raw[(~raw.seen) & (raw.quality == "85")]
    cell = cell.assign(condition=np.where(cell.method == "none", cell.shield, cell.shield + " + " + cell.method))
    wide = cell.pivot_table(index=["source_hq", "target"], columns="condition", values=f"s_to_source_{MAIN}")
    wide = wide[wide["clean"] >= tau[MAIN]["tau_matched"]]
    columns = ["clean", "DF-RAP", "DF-RAP + purifier"]
    distance = sum(((wide[c] - wide[c].median()) / wide[c].std()).abs() for c in columns)
    return distance.idxmin()


def fig_rq2_examples(raw, tau):
    """Appendix: one typical pair; rows = what SimSwap is fed, columns = that input at q = 85, its difference to the
    unprotected download (×10), swaps at five qualities with the main judge's score (recomputed here, and compared
    with eval_scores.csv: a large difference means the CSV was not made from these shields and this checkpoint)."""
    import compression
    import dfrap_api as api
    import rq1
    from purifier.evaluate import BASELINES
    from purifier.model import as_purifier, load_purifier
    source_hq, target = typical_rq2_pair(raw, tau)
    target_hq = int(target.replace("hq", ""))
    print(f"RQ2 example grid: source hq {source_hq}, target hq {target_hq}")
    shield_dir = ROOT / "data" / "rq1" / "shields"
    rows = [("clean", "none"), ("DF-RAP", "none"), ("DF-RAP", "median"), ("DF-RAP", "purifier"), ("clean", "purifier")]
    row_names = ["unprotected", "DF-RAP", "DF-RAP\n+ median", "DF-RAP\n+ purifier", "unprotected\n+ purifier"]
    shown = [None, 92, 85, 70, 50]
    simG = api.load_simswap()
    judge = metrics.adaface_embedder(api.DEVICE)
    purify = as_purifier(load_purifier(RQ2_RUN / "best.pt", api.DEVICE))
    clean = rq1.load_condition("clean", source_hq, shield_dir)
    target_image = rq1.load_target(target_hq)
    source_embedding = judge(clean)
    pair = raw[(raw.source_hq == source_hq) & (raw.target == target)].set_index(["shield", "method", "quality"])
    columns = ["input (q = 85)", "target / 10·Δ"] + [f"q = {rq1.quality_name(q)}" for q in shown]
    fig, axes = plt.subplots(len(rows), len(columns), figsize=(TEXT_WIDTH, 5.4))
    worst = 0.0
    for r, (condition, method) in enumerate(rows):
        source = rq1.load_condition(condition, source_hq, shield_dir)
        for c, quality in enumerate(shown):
            downloaded = compression.jpeg(source, quality)
            if method == "none":
                fed = downloaded
            elif method == "purifier":
                fed = compression.png8(purify(downloaded))
            else:
                fed = BASELINES[method](downloaded)
            swap = api.swap(fed, target_image, simG)
            score = metrics.cos(judge(swap), source_embedding)
            name = rq1.quality_name(quality)
            worst = max(worst, abs(score - pair.loc[(condition, method, name)][f"s_to_source_{MAIN}"]))
            ax = axes[r, c + 2]
            ax.imshow(compression.to_uint8(swap))
            verdict = "accepted" if score >= tau[MAIN]["tau_matched"] else "rejected"
            ax.set_xlabel(f"{score:.2f} ({verdict})", fontsize=6.5, labelpad=1.5, color=INK)
            if quality == 85:
                axes[r, 0].imshow(compression.to_uint8(fed))
                if (condition, method) == ("clean", "none"):
                    axes[r, 1].imshow(compression.to_uint8(target_image * 2 - 1))
                else:
                    difference = (fed - compression.jpeg(clean, 85)) * 10
                    axes[r, 1].imshow(compression.to_uint8(difference.clamp(-1, 1)))
        axes[r, 0].set_ylabel(row_names[r], fontsize=7.5, color=INK)
    print(f"  max |score here − eval_scores.csv| = {worst:.3f} (≈ 0.01 or less: same shields and checkpoint)")
    for ax, title in zip(axes[0], columns):
        ax.set_title(title, fontsize=7, color=INK)
    for ax in axes.flat:
        ax.set_xticks([]); ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.tight_layout(h_pad=0.3, w_pad=0.2)
    fig.savefig(FIGS / "rq2_examples.pdf", dpi=150, **PDF)
    plt.close(fig)


def double_jpeg_check(source_hqs):
    """Why the extra JPEG (q = 75) zig-zags with q: mean PSNR vs the clean original of J_75(J_q(·)), for the unprotected
    photo and its DF-RAP shield. Re-encoding a JPEG loses most when the two quantisation tables do not align."""
    import compression
    import rq1
    shield_dir = ROOT / "data" / "rq1" / "shields"
    rows = []
    for hq in source_hqs:
        clean = rq1.load_condition("clean", hq, shield_dir, "cpu")
        for condition in ["clean", "DF-RAP"]:
            source = clean if condition == "clean" else rq1.load_condition(condition, hq, shield_dir, "cpu")
            for name in QUALITIES:
                quality = None if name == "none" else int(name)
                twice = compression.jpeg(compression.jpeg(source, quality), 75)
                rows.append(dict(condition=condition, quality=name, psnr=metrics.psnr(twice, clean)))
    return pd.DataFrame(rows).groupby(["condition", "quality"], sort=False).psnr.mean().unstack("quality")[QUALITIES]


def print_numbers_rq2(pi, stopped, rates, quality, raw, pi_rq1, val_log):
    """Every RQ2 number quoted in the report, and the checks behind them."""
    import torch
    from purifier.model import ResidualUNet, n_parameters
    show = lambda table, value: (table.apply(lambda r: f"{r[value]:.3f} [{r.ci_low:.3f},{r.ci_high:.3f}]", axis=1)
                                 .unstack("quality")[QUALITIES])
    print("\n======== RQ2 ========")
    print(f"{raw.source_hq.nunique()} test sources, {len(raw)} rows; inputs: {sorted(pi.index.unique('shield'))}")
    print("RQ2 PI′ unseen (95 % CI), by judge:")
    print(show(pi.xs("unseen", level="target_set"), "PI").sort_index(level=["judge", "shield"]))
    half = (pi.ci_high - pi.ci_low).groupby(level="judge").max() / 2
    print("max CI half-width of PI′ per judge:", half.round(3).to_dict())
    purified = pi[pi.index.get_level_values("shield").isin(PURIFIED[:3])]
    every_purified = pi[pi.index.get_level_values("shield").isin(PURIFIED)]
    print("max CI half-width of PI′ over every purified input (incl. unprotected + purifier), all judges, unseen:",
          round(((every_purified.ci_high - every_purified.ci_low) / 2).xs("unseen", level="target_set").max(), 4))
    filters = pi.xs("unseen", level="target_set").loc[["DF-RAP + gauss", "DF-RAP + median"]].PI
    print(f"blur and median PI′, unseen, over q and judges: min {filters.min():.3f}, max {filters.max():.3f}")
    print("purified inputs, PI′ max over q, by judge × target set:")
    print(purified.PI.groupby(level=["shield", "target_set", "judge"]).max().unstack(["target_set", "judge"]).round(3))
    print("purified inputs, PI′ min over q:",
          purified.PI.groupby(level=["shield", "judge"]).min().unstack("judge").round(3).to_dict())
    print("RQ2 breaking points (mildest q with PI′ < 0.1):")
    print(metrics.breaking_points(pi, QUALITIES, PI_BROKEN).unstack("judge"))
    print("RQ2 stopped rate unseen (95 % CI), by judge:")
    print(show(stopped.xs("unseen", level="target_set"), "stopped").sort_index(level=["judge", "shield"]))
    half = (stopped.ci_high - stopped.ci_low).groupby(level="judge").max() / 2
    print("max CI half-width of the stopped rate per judge:", half.round(3).to_dict())
    print("share of swaps verified (s ≥ τ), unseen: clean_pass = unprotected, shield_pass = this input:")
    passes = stopped.xs("unseen", level="target_set")[["clean_pass", "shield_pass"]]
    print(passes.shield_pass.unstack("quality")[QUALITIES].round(3).sort_index(level=["judge", "shield"]))
    print("unprotected pass rate:", passes.clean_pass.groupby(level=["judge", "quality"]).first().unstack("quality")
          [QUALITIES].round(3).to_dict("index"))
    print("RQ2 success rate (share rejected at τ), unseen:")
    print(rates.xs("unseen", level="target_set").rate.unstack("quality")[QUALITIES].round(3)
          .sort_index(level=["judge", "shield"]))
    pd.set_option("display.max_rows", 200)
    print("image quality vs the clean original (mean over sources): PSNR / SSIM / LPIPS")
    for measure in ["psnr", "ssim", "lpips"]:
        print(f"  {measure}:")
        print(quality[measure].unstack("quality")[QUALITIES].round(3))
    print("|PI′ seen − unseen| of every purified input, max over q and judges:",
          round((pi.PI.xs("seen", level="target_set") - pi.PI.xs("unseen", level="target_set"))
                .loc[PURIFIED].abs().max(), 3))

    # agreement of the no-step rows with RQ1 (same pairs, same q): ≈ 0 when made from RQ1's stored shields
    rq1_raw = pd.read_csv(ROOT / "results" / "rq1" / "swap_scores.csv", dtype={"quality": str, "target": str})
    keys = ["source_hq", "target", "shield", "quality"]
    merged = raw[raw.method == "none"].merge(rq1_raw, on=keys, suffixes=("", "_rq1"))
    print(f"no-step rows vs RQ1 ({len(merged)} rows), |difference| of s_to_source (max / mean / share < 1e-3):")
    for shield, group in merged.groupby("shield"):
        for judge in JUDGES:
            d = (group[f"s_to_source_{judge}"] - group[f"s_to_source_{judge}_rq1"]).abs()
            print(f"  {shield:7s} {judge:3s} {d.max():.4f} / {d.mean():.4f} / {(d < 1e-3).mean():.3f}")
    both = pi.PI.xs("DF-RAP", level="shield") - pi_rq1.PI.xs("DF-RAP", level="shield")
    print(f"aggregated PI′ of DF-RAP, RQ2 − RQ1: max |Δ| over all cells {both.abs().max():.4f}")

    config, train = RQ2_CONFIG, RQ2_CONFIG["train"]
    steps_per_epoch = config["n_train"] // train["batch_size"]                    # drop_last=True in train.py
    net = ResidualUNet(base=train["base"], levels=train["levels"])
    print(f"purifier: base {train['base']}, {train['levels']} levels, {n_parameters(net) / 1e6:.2f} M parameters; "
          f"{config['n_train']} training photos, batch {train['batch_size']}, {train['epochs']} epochs × "
          f"{steps_per_epoch} steps = {train['epochs'] * steps_per_epoch} steps; lr {train['lr']}; "
          f"loss weights {train['weights']}; p_clean {config['p_clean']}; training q {config['qualities']}; "
          f"validation: {config['n_val_sources']} sources × (t_sh + {config['val_targets']}) at q {config['val_qualities']}")
    copied = json.loads((RQ2_DIR / "training" / "config.json").read_text())
    differing = {k: (copied[k], train.get(k, config.get(k))) for k in copied if copied[k] != train.get(k, config.get(k))}
    print("run config vs configs/rq2.json, differing keys:", differing or "none")
    best = val_log.loc[val_log.PI.idxmin()]
    print(f"validation PI′ (FaceNet, pooled q 92/85/70): before training {val_log.PI.iloc[0]:.4f}, after epoch 0 "
          f"{val_log.PI.iloc[1]:.4f}, best epoch {int(best.epoch)} {best.PI:.4f} (clean damage {best.clean_damage:.4f}), "
          f"last epoch {val_log.PI.iloc[-1]:.4f}; clean damage after epoch 0 {val_log.clean_damage.iloc[1]:.4f}, "
          f"max {val_log.clean_damage.max():.4f}; "
          f"all PI′ > 0: {(val_log.PI > 0).all()}")
    if (RQ2_RUN / "best.pt").exists():
        checkpoint = torch.load(str(RQ2_RUN / "best.pt"), map_location="cpu")
        print(f"best.pt: epoch {checkpoint.get('epoch')}, stored validation {checkpoint.get('val')}")
        del checkpoint
    if (ROOT / "data" / "rq1" / "shields" / "DF-RAP").exists():
        print("double JPEG: mean PSNR (dB) of J_75(J_q(·)) vs the clean original, all test sources:")
        print(double_jpeg_check(sorted(raw.source_hq.unique())).round(2))
    else:
        print("skip double-JPEG check: data/rq1/shields/ missing (written by notebook 03)")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--swaps", action="store_true", help="also render the qualitative swap grids (runs SimSwap)")
    args = parser.parse_args()
    FIGS.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    tau, results, scores = load_scores()
    s_imp = {j: tau[j]["s_imp_matched"] for j in JUDGES}
    thresholds = {j: tau[j]["tau_matched"] for j in JUDGES}
    pi = metrics.protection_table(scores, s_imp)                     # same cells and seed as notebook 03
    rates = metrics.rate_table(scores, thresholds)
    stopped = metrics.stopped_table(scores, thresholds)
    fig_protection(pi)
    fig_identity_transfer(scores, tau)
    fig_success(rates)
    fig_stopped(stopped)
    fig_targets(pi, dose_table(scores, tau))
    table_main(pi, stopped, rates)
    table_judges(tau)
    print_numbers(results, scores, pi, rates, stopped, tau)
    calibration = calibration_scores(tau)
    if calibration is not None:
        fig_calibration(calibration, tau)
        del calibration
    del scores, rates, stopped                      # this machine OOM-kills at ~3 GB free: one RQ at a time
    gc.collect()

    raw = pd.read_csv(RQ2_DIR / "eval_scores.csv", dtype={"quality": str, "target": str})
    scores2 = load_rq2()
    pi2 = metrics.protection_table(scores2, s_imp)
    stopped2 = metrics.stopped_table(scores2, thresholds)
    rates2 = metrics.rate_table(scores2, thresholds)
    del scores2
    gc.collect()
    quality = load_rq2_quality()
    val_log = pd.read_csv(RQ2_DIR / "training" / "val_log.csv")
    table_rq2(pi2, stopped2, quality)
    table_rq2_purified(pi2)
    table_rq2_quality(quality)
    fig_rq2(pi2)
    fig_rq2_judges(pi2)
    fig_rq2_training(val_log)
    print_numbers_rq2(pi2, stopped2, rates2, quality, raw, pi, val_log)
    if args.swaps:
        del pi, pi2, stopped2, rates2
        gc.collect()
        fig_swaps(results[["source_hq", "target", "seen", "shield", "quality", f"s_to_source_{MAIN}"]].copy(), tau)
        if (RQ2_RUN / "best.pt").exists():
            fig_rq2_examples(raw[["source_hq", "target", "seen", "shield", "method", "quality",
                                  f"s_to_source_{MAIN}"]].copy(), tau)
        else:
            print(f"skip RQ2 example grid: {(RQ2_RUN / 'best.pt').relative_to(ROOT)} missing")
    print(f"written to {FIGS.relative_to(ROOT)}/ and {TABLES.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
