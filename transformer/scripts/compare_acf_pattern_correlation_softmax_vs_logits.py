"""
Same rank-based comparison as scripts/compare_acf_pattern_correlation_by_rank.py
(sort each session's 4 heads by correlation with the ACF/timescale pattern,
average by RANK across sessions -- rank 0 = highest that session/layer,
rank 3 = lowest, plus an extra "avg over heads" summary group), but compares
two READOUTS of the same real-condition checkpoints instead of two training
conditions:

  - "post-softmax": the normal attention weight (non-negative, sums to 1
    per query) -- results/attention/*_HVA_seed0_buf250_*/attention_summary.npz
  - "pre-softmax |logit|": the raw QK^T/sqrt(head_dim) score BEFORE softmax,
    from scripts/extract_attention_logits.py's attention_summary_logits.npz.
    Un-normalized and genuinely signed, so it's fed through
    attention_width_windowed_per_query/excess as its ABSOLUTE VALUE (that
    machinery clips inputs at 0 assuming they're already a non-negative
    "attention mass" -- passing raw signed logits would silently zero out
    every negative one instead of taking its magnitude, so the abs() has to
    happen here, not inside those functions).

See conversation record: motivated by whether comparing attention across
different keys is more useful from the raw, signed, un-normalized
query-key compatibility score than from the post-softmax weight (which is
forced onto a simplex, so no key's weight is independent of what else was
in that row). This is the same trained model both ways -- no retraining --
only the readout differs.

Output:
  results/attention/acf_pattern_correlation_softmax_vs_logits.json
  results/paper_figures/11a_acf_pattern_correlation_softmax_vs_logits_layer0.png
  results/paper_figures/11b_acf_pattern_correlation_softmax_vs_logits_layer1.png

Usage:
    python scripts/compare_acf_pattern_correlation_softmax_vs_logits.py
"""
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(__file__)
OUT_DIR = os.path.join(HERE, "..", "results", "attention")
FIGURES_DIR = os.path.join(HERE, "..", "results", "paper_figures")
ACF_PATH = os.path.join(OUT_DIR, "paper_fig1f_digitized.npz")
WINDOW_RADIUS_MS = 125.0
DISPLAY_LO_MS, DISPLAY_HI_MS = 0.0, 250.0

CONDITIONS = {
    "post-softmax": (os.path.join(OUT_DIR, "*_HVA_seed0_buf250_*"), "attention_summary.npz", False),
    "pre-softmax |logit|": (os.path.join(OUT_DIR, "*_HVA_seed0_buf250_logits_*"), "attention_summary_logits.npz", True),
}
COLORS = {"post-softmax": "#1f77b4", "pre-softmax |logit|": "#9467bd"}

sys.path.insert(0, os.path.join(HERE, "..", "src"))
from attention import attention_width_windowed_excess, attention_width_windowed_per_query  # noqa: E402
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../src')))
from script_utils import (
    pearson,
    session_id_from_dirname,
    condition_dirs,
)


def correlations_for_session_dir(d, npz_name, take_abs, reference):
    npz_path = os.path.join(d, npz_name)
    if not os.path.exists(npz_path):
        return None
    data = np.load(npz_path)
    token_token_mean = data["token_token_mean"]
    if take_abs:
        token_token_mean = np.abs(token_token_mean)
    bin_centers = data["bin_centers"]

    width = attention_width_windowed_per_query(token_token_mean, bin_centers, window_radius_ms=WINDOW_RADIUS_MS)
    excess = attention_width_windowed_excess(width, bin_centers, window_radius_ms=WINDOW_RADIUS_MS)
    disp = (bin_centers >= DISPLAY_LO_MS) & (bin_centers < DISPLAY_HI_MS)
    excess_disp = excess[:, :, disp]
    if excess_disp.shape[-1] != len(reference):
        print(f"  skip {d}: bin-count mismatch ({excess_disp.shape[-1]} vs {len(reference)})")
        return None

    n_layers, n_heads, _ = excess_disp.shape
    corr = np.zeros((n_layers, n_heads))
    for layer in range(n_layers):
        for head in range(n_heads):
            corr[layer, head] = pearson(excess_disp[layer, head], reference)
    return corr


def main():
    acf = np.load(ACF_PATH)
    reference = acf["pattern_25bin"]
    print(f"loaded digitized ACF pattern from {ACF_PATH}, {len(reference)} bins")

    per_condition_sessions = {}
    for cond, (pattern, npz_name, take_abs) in CONDITIONS.items():
        dirs = condition_dirs(pattern)
        sessions = {}
        for d in dirs:
            sid = session_id_from_dirname(os.path.basename(d))
            corr = correlations_for_session_dir(d, npz_name, take_abs, reference)
            if corr is not None:
                sessions[sid] = corr
        per_condition_sessions[cond] = sessions
        print(f"[{cond}] {len(sessions)} sessions: {sorted(sessions.keys())}")

    common_sessions = sorted(set.intersection(*(set(s.keys()) for s in per_condition_sessions.values())))
    print(f"\n{len(common_sessions)} sessions have both readouts: {common_sessions}")
    if not common_sessions:
        raise SystemExit("no common sessions -- nothing to plot")

    n_layers, n_heads = next(iter(per_condition_sessions["post-softmax"].values())).shape

    ranked = {}
    for cond in CONDITIONS:
        rows = []
        for s in common_sessions:
            corr = per_condition_sessions[cond][s]
            rows.append(-np.sort(-corr, axis=1))  # descending along head axis, per (session, layer)
        ranked[cond] = np.stack(rows, axis=0)  # (n_sessions, n_layers, n_heads)

    mean = {cond: ranked[cond].mean(axis=0) for cond in CONDITIONS}
    sem = {cond: ranked[cond].std(axis=0, ddof=1) / np.sqrt(len(common_sessions)) for cond in CONDITIONS}
    head_avg_mean, head_avg_sem = {}, {}
    for cond in CONDITIONS:
        per_session_head_avg = ranked[cond].mean(axis=2)  # order-invariant average over the 4 heads
        head_avg_mean[cond] = per_session_head_avg.mean(axis=0)
        head_avg_sem[cond] = per_session_head_avg.std(axis=0, ddof=1) / np.sqrt(len(common_sessions))

    out_json = os.path.join(OUT_DIR, "acf_pattern_correlation_softmax_vs_logits.json")
    with open(out_json, "w") as f:
        json.dump({
            "common_sessions": common_sessions,
            "note": "rank 0 = highest correlation head in that (session, layer, readout), rank 3 = lowest",
            "mean": {cond: mean[cond].tolist() for cond in CONDITIONS},
            "sem": {cond: sem[cond].tolist() for cond in CONDITIONS},
            "mean_over_heads": {cond: head_avg_mean[cond].tolist() for cond in CONDITIONS},
            "sem_over_heads": {cond: head_avg_sem[cond].tolist() for cond in CONDITIONS},
        }, f, indent=2)
    print(f"saved {out_json}")

    os.makedirs(FIGURES_DIR, exist_ok=True)
    fig_names = {0: "11a_acf_pattern_correlation_softmax_vs_logits_layer0.png",
                 1: "11b_acf_pattern_correlation_softmax_vs_logits_layer1.png"}
    for layer in range(n_layers):
        fig, ax = plt.subplots(figsize=(7.2, 4.0))
        x = np.arange(n_heads)
        gap = 1.0
        x_avg = n_heads - 1 + gap + 1
        width_bar = 0.32
        conds = list(CONDITIONS.keys())
        for i, cond in enumerate(conds):
            offset = (i - 0.5) * width_bar
            ax.bar(x + offset, mean[cond][layer], width_bar, yerr=sem[cond][layer], capsize=3,
                   color=COLORS[cond], label=cond)
            ax.bar(x_avg + offset, head_avg_mean[cond][layer], width_bar, yerr=head_avg_sem[cond][layer],
                   capsize=3, color=COLORS[cond], hatch="//", edgecolor="white")
        ax.axvline((x[-1] + x_avg) / 2, color="gray", linestyle=":", linewidth=1.0)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xticks(list(x) + [x_avg])
        ax.set_xticklabels([f"rank {r}" for r in range(n_heads)] + ["avg over\nheads"])
        ax.set_xlabel("head rank within session (0 = highest corr that session, 3 = lowest)")
        ax.set_ylabel("corr(attn excess curve, ACF pattern)\nmean +/- SEM across sessions")
        ax.set_title(f"layer {layer} -- post-softmax weight vs pre-softmax |logit| (n={len(common_sessions)} sessions)")
        ax.legend(fontsize=8)
        fig.tight_layout()
        out_path = os.path.join(FIGURES_DIR, fig_names.get(layer, f"11_acf_pattern_correlation_softmax_vs_logits_layer{layer}.png"))
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"saved {out_path}")


if __name__ == "__main__":
    main()
