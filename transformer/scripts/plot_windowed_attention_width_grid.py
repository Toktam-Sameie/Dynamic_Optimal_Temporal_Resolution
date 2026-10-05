"""
One combined figure laying out scripts/plot_windowed_attention_width.py's
per-session windowed attention-width curves side by side -- all sessions in
one image, grid = (session rows) x (layer columns), 4 head lines per
subplot. NOT an average/aggregate across sessions or heads (see
cross_session_width_excess_final.py for that kind of analysis) -- this is
purely a layout convenience so every session's already-computed curve can be
eyeballed together instead of opening 9 separate PNGs.

ADDITIVE ONLY: reads each session's attention_width_windowed_summary.npz
(written by plot_windowed_attention_width.py -- run that first if a session
is missing one), writes two new combined PNGs, touches nothing else.

Output:
  results/attention/attention_width_windowed_grid_seed0_buf250.png
  results/attention/attention_width_windowed_excess_grid_seed0_buf250.png

Usage:
    python scripts/plot_windowed_attention_width_grid.py
"""
import glob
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
)

HERE = os.path.dirname(__file__)
OUT_DIR = os.path.join(HERE, "..", "results", "attention")


def load_sessions():
    pattern = os.path.join(OUT_DIR, "*_HVA_seed0_buf250_*", "attention_width_windowed_summary.npz")
    paths = sorted(
        p for p in glob.glob(pattern)
        if "shuffledlabels" not in p and "shuffledspikes" not in p and "multisession" not in p
    )
    sessions = {}
    for p in paths:
        sid = session_id_from_dirname(os.path.basename(os.path.dirname(p)))
        sessions[sid] = np.load(p)
    return sessions


def plot_grid(sessions, key, ylabel, title, out_path, null_key=None):
    session_ids = sorted(sessions.keys())
    n_sessions = len(session_ids)
    first = sessions[session_ids[0]]
    n_layers = first[key].shape[0]
    n_heads = first[key].shape[1]
    colors = plt.cm.tab10.colors

    fig, axes = plt.subplots(
        n_sessions, n_layers, figsize=(4.2 * n_layers, 2.0 * n_sessions),
        squeeze=False, sharex=True,
    )
    for row, sid in enumerate(session_ids):
        d = sessions[sid]
        bc = d["bin_centers_display"]
        values = d[key]
        for l in range(n_layers):
            ax = axes[row][l]
            if null_key is not None:
                ax.plot(bc, d[null_key], color="black", linestyle="--", linewidth=1.0)  # null is one 1D curve, same for every (layer,head)
            else:
                ax.axhline(0, color="black", linestyle="--", linewidth=1.0)
            for h in range(n_heads):
                ax.plot(bc, values[l, h], color=colors[h % len(colors)], linewidth=1.2,
                         marker="o", markersize=1.8, label=f"head {h}")
            if row == 0:
                ax.set_title(f"layer {l}", fontsize=10)
            if l == 0:
                ax.set_ylabel(f"{sid}\n{ylabel}", fontsize=7.5)
            if row == n_sessions - 1:
                ax.set_xlabel("query time (ms)", fontsize=8)
            ax.tick_params(labelsize=6.5)
            if row == 0 and l == n_layers - 1:
                ax.legend(fontsize=6, loc="upper right")

    fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out_path}")


def main():
    sessions = load_sessions()
    print(f"{len(sessions)} sessions with windowed summaries: {sorted(sessions.keys())}")
    if not sessions:
        print("no attention_width_windowed_summary.npz files found -- run scripts/plot_windowed_attention_width.py first")
        return

    plot_grid(
        sessions, key="width_windowed", ylabel="width (ms)",
        title="Windowed (+/-125ms) attention width -- all sessions, per head, per layer\n"
              "(real, HVA, seed0, buf250; dashed = windowed uniform-attention null; not averaged across sessions/heads)",
        out_path=os.path.join(OUT_DIR, "attention_width_windowed_grid_seed0_buf250.png"),
        null_key="null_windowed",
    )
    plot_grid(
        sessions, key="excess_windowed", ylabel="excess (ms)",
        title="Windowed (+/-125ms) attention width excess -- all sessions, per head, per layer\n"
              "(real, HVA, seed0, buf250; dashed = 0, i.e. windowed uniform-attention null; not averaged across sessions/heads)",
        out_path=os.path.join(OUT_DIR, "attention_width_windowed_excess_grid_seed0_buf250.png"),
        null_key=None,
    )


if __name__ == "__main__":
    main()
