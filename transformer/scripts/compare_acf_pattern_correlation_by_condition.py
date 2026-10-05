"""
Compares, per (layer, head), how much each of the three trained conditions'
attention resembles the paper's independent ACF/timescale pattern -- see
conversation record: "the correlation for real, shuffled spikes, and
shuffled label, in one bar plot for layer 0 all heads and layer 1 all
heads in two figures."

Same correlation definition as scripts/rank_heads_by_acf_pattern.py
(Pearson between the windowed attention-width-excess curve --
attention_width_windowed_per_query()/attention_width_windowed_excess(),
src/attention.py, restricted to the [0,250)ms display range -- and the
digitized Integration-Split ACF pattern,
results/attention/paper_fig1f_digitized.npz), computed here for all three
conditions (real / shuffledlabels / shuffledspikes) instead of just real,
and always recomputed directly from each session's attention_summary.npz
(not the real-only *_windowed_summary.npz side files some other scripts
save) so all three conditions go through identical code.

Only sessions that have a buf250 seed0 attention_summary.npz for ALL THREE
conditions are used, so bars are a fair like-for-like comparison across
conditions (as of 2026-09-10 that's 11 sessions -- real-condition
attention extraction lags behind the shuffled controls for 8 sessions, see
[[transformer-project-shuffled-controls-status]]/job-run-health memory;
re-run this script once those catch up to pick up more sessions
automatically, no code change needed).

Output:
  results/attention/acf_pattern_correlation_by_condition.json  (per-session,
      per-layer, per-head correlation for all 3 conditions, plus the
      per-(layer,head,condition) mean/SEM used in the plots)
  results/paper_figures/08a_acf_pattern_correlation_by_condition_layer0.png
  results/paper_figures/08b_acf_pattern_correlation_by_condition_layer1.png

Usage:
    python scripts/compare_acf_pattern_correlation_by_condition.py
"""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../src')))
from script_utils import (
    session_id_from_dirname,
    condition_dirs,
    pearson,
)

HERE = os.path.dirname(__file__)
OUT_DIR = os.path.join(HERE, "..", "results", "attention")
FIGURES_DIR = os.path.join(HERE, "..", "results", "paper_figures")
ACF_PATH = os.path.join(OUT_DIR, "paper_fig1f_digitized.npz")
WINDOW_RADIUS_MS = 125.0
DISPLAY_LO_MS, DISPLAY_HI_MS = 0.0, 250.0

CONDITIONS = {
    "real": os.path.join(OUT_DIR, "*_HVA_seed0_buf250_*"),
    "shuffledlabels": os.path.join(OUT_DIR, "*_HVA_shuffledlabels_seed0_buf250_*"),
    "shuffledspikes": os.path.join(OUT_DIR, "*_HVA_shuffledspikes_seed0_buf250_*"),
}
COLORS = {"real": "#1f77b4", "shuffledlabels": "#ff7f0e", "shuffledspikes": "#2ca02c"}


def sys_path_src():
    import sys
    sys.path.insert(0, os.path.join(HERE, "..", "src"))


sys_path_src()
from attention import attention_width_windowed_excess, attention_width_windowed_per_query  # noqa: E402


def correlations_for_session_dir(d, reference):
    npz_path = os.path.join(d, "attention_summary.npz")
    if not os.path.exists(npz_path):
        return None
    data = np.load(npz_path)
    token_token_mean = data["token_token_mean"]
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
    for cond, pattern in CONDITIONS.items():
        dirs = condition_dirs(pattern)
        sessions = {}
        for d in dirs:
            sid = session_id_from_dirname(os.path.basename(d))
            corr = correlations_for_session_dir(d, reference)
            if corr is not None:
                sessions[sid] = corr
        per_condition_sessions[cond] = sessions
        print(f"[{cond}] {len(sessions)} sessions with usable attention_summary.npz: {sorted(sessions.keys())}")

    common_sessions = sorted(set.intersection(*(set(s.keys()) for s in per_condition_sessions.values())))
    print(f"\n{len(common_sessions)} sessions have all 3 conditions -- using these for the comparison: {common_sessions}")
    if not common_sessions:
        raise SystemExit("no sessions have all 3 conditions -- nothing to plot")

    n_layers, n_heads = next(iter(per_condition_sessions["real"].values())).shape

    # stacked[cond] : (n_sessions, n_layers, n_heads)
    stacked = {
        cond: np.stack([per_condition_sessions[cond][s] for s in common_sessions], axis=0)
        for cond in CONDITIONS
    }
    mean = {cond: stacked[cond].mean(axis=0) for cond in CONDITIONS}          # (n_layers, n_heads)
    sem = {cond: stacked[cond].std(axis=0, ddof=1) / np.sqrt(len(common_sessions)) for cond in CONDITIONS}

    out_json = os.path.join(OUT_DIR, "acf_pattern_correlation_by_condition.json")
    with open(out_json, "w") as f:
        json.dump({
            "common_sessions": common_sessions,
            "per_session": {
                cond: {s: per_condition_sessions[cond][s].tolist() for s in common_sessions}
                for cond in CONDITIONS
            },
            "mean": {cond: mean[cond].tolist() for cond in CONDITIONS},
            "sem": {cond: sem[cond].tolist() for cond in CONDITIONS},
        }, f, indent=2)
    print(f"saved {out_json}")

    os.makedirs(FIGURES_DIR, exist_ok=True)
    fig_names = {0: "08a_acf_pattern_correlation_by_condition_layer0.png",
                 1: "08b_acf_pattern_correlation_by_condition_layer1.png"}
    for layer in range(n_layers):
        fig, ax = plt.subplots(figsize=(6.5, 4.0))
        x = np.arange(n_heads)
        width_bar = 0.25
        for i, cond in enumerate(CONDITIONS):
            offset = (i - 1) * width_bar
            ax.bar(
                x + offset, mean[cond][layer], width_bar,
                yerr=sem[cond][layer], capsize=3, color=COLORS[cond], label=cond,
            )
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels([f"head {h}" for h in range(n_heads)])
        ax.set_ylabel("corr(attn excess curve, ACF pattern)\nmean +/- SEM across sessions")
        ax.set_title(f"layer {layer} -- attn-vs-ACF-pattern correlation by condition (n={len(common_sessions)} sessions)")
        ax.legend(fontsize=8)
        fig.tight_layout()
        name = fig_names.get(layer, f"08_acf_pattern_correlation_by_condition_layer{layer}.png")
        out_path = os.path.join(FIGURES_DIR, name)
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"saved {out_path}")


if __name__ == "__main__":
    main()
