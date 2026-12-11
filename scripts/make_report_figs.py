"""Figures and tables of the report (report/figs/*.pdf, report/tables/*.tex), from the committed RQ1 results.

Reads results/rq1/swap_scores.csv and configs/tau.json, aggregates them with the same functions as
notebooks/03_RQ1.ipynb (src/metrics.py), and prints every number quoted in the report text so it can be checked.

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
JUDGES = ["FN", "ADA", "AF"]
JUDGE_LABELS = {"FN": "FaceNet (main)", "ADA": "AdaFace", "AF": "ArcFace (attacked)"}
QUALITIES = ["none", "95", "92", "90", "85", "80", "70", "50"]
SHIELDS = ["PGD", "DF-RAP", "PGD-EOT"]
CONDITIONS = ["clean"] + SHIELDS
# categorical slots 1-3 of the dataviz skill's validated default palette; markers = secondary encoding (print, CVD)
COLORS = {"PGD": "#257de0", "DF-RAP": "#f47230", "PGD-EOT": "#00b894"}
MARKERS = {"PGD": "o", "DF-RAP": "s", "PGD-EOT": "^"}
INK, INK_2, GRID = "#1d1d1f", "#5f5e5a", "#e6e6e6"
TEXT_WIDTH, COLUMN_WIDTH = 6.69, 3.27      # inches: 17 cm text width (a4, 2 cm margins), two columns
PI_BROKEN = json.loads((ROOT / "configs" / "rq1.json").read_text())["pi_broken"]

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


def table_success(rates, pi):
    """LaTeX rows: PI′_FN and AdaFace success rate on unseen targets, at selected qualities."""
    pi_shown, rate_shown = ["none", "92", "85", "70", "50"], ["92", "85", "70", "50"]
    lines = []
    for shield in ["clean"] + SHIELDS:
        if shield == "clean":
            pi_cells = ["--"] * len(pi_shown)
        else:
            pi_cells = [f"{pi.loc[(shield, 'unseen', q, 'FN')].PI:.2f}" for q in pi_shown]
        rate_cells = [f"{rates.loc[(shield, 'unseen', q, 'ADA')].rate:.2f}" for q in rate_shown]
        name = r"clean$^\ast$" if shield == "clean" else shield
        lines.append(f"{name} & " + " & ".join(pi_cells) + " & " + " & ".join(rate_cells) + r" \\")
    (TABLES / "rq1_main.tex").write_text("% generated by scripts/make_report_figs.py, do not edit\n"
                                         + "\n".join(lines) + "\n")


def table_judges(tau):
    lines = [f"{JUDGE_LABELS[j].split(' (')[0]} & {tau[j]['tau_matched']:.3f} & {tau[j]['s_imp_matched']:.3f} & "
             f"{tau[j]['genuine_mean']:.2f} & {tau[j]['TAR_matched']:.2f} & {tau[j]['d_prime']:.1f} \\\\" for j in JUDGES]
    (TABLES / "judges.tex").write_text("% generated by scripts/make_report_figs.py, do not edit\n"
                                       + "\n".join(lines) + "\n")


def typical_pair(results, tau):
    """An unseen pair whose clean swap passes FaceNet's τ and whose FN scores at q = 85 (clean, PGD, DF-RAP) are each
    closest to the median over such pairs: a typical example, not a hand-picked one."""
    cell = results[(~results.seen) & (results.quality == "85")]
    wide = cell.pivot_table(index=["source_hq", "target"], columns="shield", values="s_to_source_FN", observed=True)
    wide = wide[wide["clean"] >= tau["FN"]["tau_matched"]]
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
            score = pair_rows.loc[(condition, name)].s_to_source_FN
            ax = axes[row, column + 2]
            ax.imshow(swaps[condition, name])
            verdict = "accepted" if score >= tau["FN"]["tau_matched"] else "rejected"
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


def print_numbers(results, scores, pi, rates, tau):
    """Every number quoted in the report text, so the text can be checked against the data."""
    pd.set_option("display.width", 200)
    print("PI′ unseen (95 % CI), FN / ADA / AF:")
    print(pi.xs("unseen", level="target_set").apply(lambda r: f"{r.PI:.2f} [{r.ci_low:.2f},{r.ci_high:.2f}]", axis=1)
          .unstack("quality")[QUALITIES])
    print("breaking points (mildest q with PI′ < 0.1):")
    print(metrics.breaking_points(pi, QUALITIES, PI_BROKEN).unstack("judge"))
    print("success rate / clean pass rate, unseen:")
    print(rates.xs("unseen", level="target_set").rate.unstack("quality")[QUALITIES].round(2))
    seen = pi.PI.unstack("target_set")
    print("PI′ seen − unseen: min / max over all cells", round((seen.seen - seen.unseen).min(), 3),
          round((seen.seen - seen.unseen).max(), 3))
    dfrap_minus_eot = (pi.xs("PGD-EOT", level="shield").PI - pi.xs("DF-RAP", level="shield").PI).xs("unseen", level=0)
    print("PI′ PGD-EOT − DF-RAP (unseen):"); print(dfrap_minus_eot.unstack("quality")[QUALITIES].round(2))
    # dose-response: PI′ on unseen targets by quartile of the target's similarity to t_sh (judge's own embedding)
    unseen = scores[(~scores.seen) & scores.quality.isin(["none", "85"])].copy()
    unseen["quality"] = unseen.quality.cat.remove_unused_categories()
    unseen["bin"] = unseen.groupby("judge", observed=True).target_to_tsh.transform(lambda s: pd.qcut(s, 4, labels=False))
    dose = metrics.protection_table(unseen, {j: tau[j]["s_imp_matched"] for j in JUDGES}, cells=("bin", "quality", "judge"))
    print("PI′ by quartile of similarity(target, t_sh), Q1 = least similar:")
    print(dose.PI.unstack("bin").round(2))
    prior = (results[results.shield != "clean"].assign(dsr=lambda r: r.s_to_source_AF < 0.4)
             .groupby(["shield", "quality"], observed=True).dsr.mean().unstack("quality")[QUALITIES])
    print("DF-RAP's SimSwap defence success rate (ArcFace sim < 0.4), all pairs:"); print(prior.round(2))
    clean_dsr = (results[results.shield == "clean"].s_to_source_AF < 0.4).mean()
    print(f"same rate for clean swaps: {clean_dsr:.3f}")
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
    fig_protection(pi)
    table_success(rates, pi)
    table_judges(tau)
    print_numbers(results, scores, pi, rates, tau)
    if args.swaps:
        del scores, pi, rates                 # SimSwap on CPU needs the RAM (this machine OOM-kills at ~3 GB free)
        gc.collect()
        fig_swaps(results[["source_hq", "target", "seen", "shield", "quality", "s_to_source_FN"]].copy(), tau)
    print(f"written to {FIGS.relative_to(ROOT)}/ and {TABLES.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
