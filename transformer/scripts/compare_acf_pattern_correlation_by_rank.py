"""
Same comparison as scripts/compare_acf_pattern_correlation_by_condition.py
(real vs shuffledlabels vs shuffledspikes, per layer), but instead of
averaging head-index-matched values across sessions (head 0 with head 0,
etc. -- which relies on all sessions sharing the same initial attention
weights, see conversation record), this RANKS each session's 4 heads by
their correlation with the ACF pattern (rank 0 = highest correlation that
session/layer/condition, rank 3 = lowest) and averages by RANK across
sessions instead -- "sort the attention heads in each version based on
correlation with the temporal scale and average the same ranks together."

This is robust to heads specializing into different roles in different
sessions (no assumption that "head 0" means the same thing across
sessions) at the cost of losing head identity -- rank 0 in one session
might be head 2, in another head 0.

Reuses the exact same data loading / correlation computation as
compare_acf_pattern_correlation_by_condition.py (same common-session
intersection, same Pearson-vs-ACF-pattern definition) -- only the
aggregation axis changes.

Output:
  results/attention/acf_pattern_correlation_by_rank.json
  results/paper_figures/09a_acf_pattern_correlation_by_rank_layer0.png
  results/paper_figures/09b_acf_pattern_correlation_by_rank_layer1.png

Usage:
    python scripts/compare_acf_pattern_correlation_by_rank.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(__file__)
sys_path_needed = os.path.join(HERE)
import sys
sys.path.insert(0, sys_path_needed)
from compare_acf_pattern_correlation_by_condition import (  # noqa: E402
    ACF_PATH, CONDITIONS, COLORS, OUT_DIR, condition_dirs, correlations_for_session_dir,
    session_id_from_dirname,
)

FIGURES_DIR = os.path.join(HERE, "..", "results", "paper_figures")


def main():
    acf = np.load(ACF_PATH)
    reference = acf["pattern_25bin"]
    print(f"loaded digitized ACF pattern from {ACF_PATH}, {len(reference)} bins")

    per_condition_sessions = {}
    for cond, pattern in CONDITIONS.items():
        dirs = condition_dirs(pattern)
        sessions = {}
        for d in dirs:
            sid = session_id_from_dirname(os.path.basename(d))
            corr = correlations_for_session_dir(d, reference)
            if corr is not None:
                sessions[sid] = corr
        per_condition_sessions[cond] = sessions

    common_sessions = sorted(set.intersection(*(set(s.keys()) for s in per_condition_sessions.values())))
    print(f"{len(common_sessions)} sessions have all 3 conditions: {common_sessions}")
    if not common_sessions:
        raise SystemExit("no sessions have all 3 conditions -- nothing to plot")

    n_layers, n_heads = next(iter(per_condition_sessions["real"].values())).shape

    # ranked[cond]: (n_sessions, n_layers, n_heads) -- heads sorted descending
    # by correlation WITHIN each (session, layer), independently per condition.
    ranked = {}
    for cond in CONDITIONS:
        rows = []
        for s in common_sessions:
            corr = per_condition_sessions[cond][s]  # (n_layers, n_heads)
            sorted_corr = -np.sort(-corr, axis=1)  # descending along head axis
            rows.append(sorted_corr)
        ranked[cond] = np.stack(rows, axis=0)

    mean = {cond: ranked[cond].mean(axis=0) for cond in CONDITIONS}
    sem = {cond: ranked[cond].std(axis=0, ddof=1) / np.sqrt(len(common_sessions)) for cond in CONDITIONS}

    # Average over heads (= average over ranks, since rank is just a sort of
    # the same 4 head values -- the mean is order-invariant). Computed from
    # each session's own per-head mean so the SEM-across-sessions is the
    # actual sampling error of "this session's across-head average", not
    # just an average of the four per-rank SEMs above.
    head_avg_mean = {}
    head_avg_sem = {}
    for cond in CONDITIONS:
        per_session_head_avg = ranked[cond].mean(axis=2)  # (n_sessions, n_layers) -- order-invariant
        head_avg_mean[cond] = per_session_head_avg.mean(axis=0)
        head_avg_sem[cond] = per_session_head_avg.std(axis=0, ddof=1) / np.sqrt(len(common_sessions))

    out_json = os.path.join(OUT_DIR, "acf_pattern_correlation_by_rank.json")
    with open(out_json, "w") as f:
        json.dump({
            "common_sessions": common_sessions,
            "note": "rank 0 = highest correlation head in that (session, layer, condition), rank 3 = lowest",
            "mean": {cond: mean[cond].tolist() for cond in CONDITIONS},
            "sem": {cond: sem[cond].tolist() for cond in CONDITIONS},
            "mean_over_heads": {cond: head_avg_mean[cond].tolist() for cond in CONDITIONS},
            "sem_over_heads": {cond: head_avg_sem[cond].tolist() for cond in CONDITIONS},
        }, f, indent=2)
    print(f"saved {out_json}")

    os.makedirs(FIGURES_DIR, exist_ok=True)
    fig_names = {0: "09a_acf_pattern_correlation_by_rank_layer0.png",
                 1: "09b_acf_pattern_correlation_by_rank_layer1.png"}
    for layer in range(n_layers):
        fig, ax = plt.subplots(figsize=(7.2, 4.0))
        x = np.arange(n_heads)
        gap = 1.0  # extra spacing before the "avg over heads" summary group
        x_avg = n_heads - 1 + gap + 1
        width_bar = 0.25
        for i, cond in enumerate(CONDITIONS):
            offset = (i - 1) * width_bar
            ax.bar(
                x + offset, mean[cond][layer], width_bar,
                yerr=sem[cond][layer], capsize=3, color=COLORS[cond], label=cond,
            )
            ax.bar(
                x_avg + offset, head_avg_mean[cond][layer], width_bar,
                yerr=head_avg_sem[cond][layer], capsize=3, color=COLORS[cond], hatch="//", edgecolor="white",
            )
        ax.axvline((x[-1] + x_avg) / 2, color="gray", linestyle=":", linewidth=1.0)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xticks(list(x) + [x_avg])
        ax.set_xticklabels([f"rank {r}" for r in range(n_heads)] + ["avg over\nheads"])
        ax.set_xlabel("head rank within session (0 = highest corr that session, 3 = lowest)")
        ax.set_ylabel("corr(attn excess curve, ACF pattern)\nmean +/- SEM across sessions")
        ax.set_title(f"layer {layer} -- attn-vs-ACF-pattern correlation by RANK (n={len(common_sessions)} sessions)")
        ax.legend(fontsize=8)
        fig.tight_layout()
        out_path = os.path.join(FIGURES_DIR, fig_names.get(layer, f"09_acf_pattern_correlation_by_rank_layer{layer}.png"))
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"saved {out_path}")


if __name__ == "__main__":
    main()
