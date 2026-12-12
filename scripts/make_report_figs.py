"""Figures and tables of the report (report/figs/*.pdf, report/tables/*.tex), from the committed RQ1 results.

Reads results/rq1/swap_scores.csv and configs/tau.json, aggregates them with the same functions as
notebooks/03_RQ1.ipynb (src/metrics.py), and prints every number quoted in the report text so it can be checked.
The calibration histograms re-score the cached judge embeddings of the training photos
(data/rq1/calibration_embeddings.npz, written by notebook 03) and check that they reproduce configs/tau.json;
if the cache is missing, that figure is skipped.

    conda run -n dfrap python scripts/make_report_figs.py            # plots + tables (CPU, ~1 min)
    conda run -n dfrap python scripts/make_report_figs.py --swaps    # + the qualitative swap grid (runs SimSwap)

--swaps needs the saved shields (data/rq1/shields/, written by notebook 03) and the DF-RAP weights; it runs on CPU
if the GPU is hidden (CUDA_VISIBLE_DEVICES=""). Everything else only needs the CSVs.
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
    fig.savefig(FIGS / "rq1_protection.pdf")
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


def table_breaking(pi, stopped):
    """LaTeX rows: breaking points (mildest q with the measure < 0.1; -- = never in the sweep) per shield, measure,
    judge and target set."""
    points = {"$\\PIp$": metrics.breaking_points(pi, QUALITIES, PI_BROKEN),
              "stopped": metrics.breaking_points(stopped, QUALITIES, PI_BROKEN, value="stopped")}
    lines = []
    for shield in SHIELDS:
        for k, (measure, table) in enumerate(points.items()):
            cells = [table.loc[(shield, target_set, judge)] for target_set in ("unseen", "seen") for judge in JUDGES]
            cells = ["--" if c is None else str(c) for c in cells]
            lines.append(f"{shield if k == 0 else ''} & {measure} & " + " & ".join(cells) + r" \\")
        if shield != SHIELDS[-1]:
            lines.append(r"\addlinespace")
    (TABLES / "breaking.tex").write_text("% generated by scripts/make_report_figs.py, do not edit\n"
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
    fig.savefig(FIGS / "rq1_identity.pdf")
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
    fig.savefig(FIGS / "rq1_success.pdf")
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
    fig.savefig(FIGS / "rq1_stopped.pdf")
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
    fig.savefig(FIGS / "rq1_targets.pdf")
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
    fig.savefig(FIGS / "calibration.pdf")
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
    fig.savefig(FIGS / "rq1_swaps.pdf", dpi=150)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--swaps", action="store_true", help="also render the qualitative swap grid (runs SimSwap)")
    args = parser.parse_args()
    FIGS.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    tau, results, scores = load_scores()
    s_imp = {j: tau[j]["s_imp_matched"] for j in JUDGES}
    pi = metrics.protection_table(scores, s_imp)                     # same cells and seed as notebook 03
    rates = metrics.rate_table(scores, {j: tau[j]["tau_matched"] for j in JUDGES})
    stopped = metrics.stopped_table(scores, {j: tau[j]["tau_matched"] for j in JUDGES})
    fig_protection(pi)
    fig_identity_transfer(scores, tau)
    fig_success(rates)
    fig_stopped(stopped)
    fig_targets(pi, dose_table(scores, tau))
    table_main(pi, stopped, rates)
    table_breaking(pi, stopped)
    table_judges(tau)
    print_numbers(results, scores, pi, rates, stopped, tau)
    calibration = calibration_scores(tau)
    if calibration is not None:
        fig_calibration(calibration, tau)
        del calibration
    if args.swaps:
        del scores, pi, rates, stopped              # SimSwap on CPU needs the RAM (this machine OOM-kills at ~3 GB free)
        gc.collect()
        fig_swaps(results[["source_hq", "target", "seen", "shield", "quality", f"s_to_source_{MAIN}"]].copy(), tau)
    print(f"written to {FIGS.relative_to(ROOT)}/ and {TABLES.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
