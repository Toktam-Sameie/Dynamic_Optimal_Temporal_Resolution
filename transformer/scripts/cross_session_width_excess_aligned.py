"""
Re-does results/attention/cross_session_width_excess_seed0_n16.png's
aggregation, but grouping each session's 4 heads by the consensus cluster
assignment from scripts/check_head_alignment.py instead of by raw head
index -- see that script's docstring for why raw head index turned out NOT
to be a valid grouping key (identity permutation held for only 1/16
sessions in layer 0, 5/16 in layer 1).

Produces the same style of plot (mean +/- SEM across sessions per
layer/cluster) so it's a direct, visual before/after comparison against the
original index-grouped plot.

Usage:
    python scripts/cross_session_width_excess_aligned.py
"""
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(__file__)
sys.path.insert(0, HERE)
from check_head_alignment import session_id_from_dirname, consensus_align, PATTERN, OUT_DIR  # noqa: E402


def main():
    paths = sorted(p for p in glob.glob(PATTERN) if "multisession" not in p)
    sessions = [session_id_from_dirname(os.path.basename(os.path.dirname(p))) for p in paths]

    curves_by_session = {}
    bin_centers = None
    for p, s in zip(paths, sessions):
        d = np.load(p)
        curves_by_session[s] = d["attention_width_excess"]
        if bin_centers is None:
            bin_centers = d["bin_centers"]
    n_layers, n_heads, n_bins = next(iter(curves_by_session.values())).shape

    fig, axes = plt.subplots(n_layers, 1, figsize=(8, 4.2 * n_layers), squeeze=False)
    axes = axes[:, 0]
    for layer, ax in zip(range(n_layers), axes):
        assignments, _, _ = consensus_align(curves_by_session, layer, n_heads)
        # cluster c -> (n_sessions_in_cluster, n_bins) array of that session's head assigned to c
        clustered = {c: [] for c in range(n_heads)}
        for s in sessions:
            actual = curves_by_session[s][layer]
            for head_i, cluster in enumerate(assignments[s]):
                clustered[cluster].append(actual[head_i])

        for c in range(n_heads):
            arr = np.stack(clustered[c])  # (n_sessions, n_bins) -- one curve per session, consensus-aligned
            mean = arr.mean(axis=0)
            sem = arr.std(axis=0, ddof=1) / np.sqrt(arr.shape[0])
            ax.plot(bin_centers, mean, marker="o", ms=3, label=f"cluster {c} (n={arr.shape[0]} sessions)")
            ax.fill_between(bin_centers, mean - sem, mean + sem, alpha=0.2)
        ax.axhline(0, color="black", ls="--", lw=1, label="uniform-attention null (=0)")
        ax.set_title(f"layer {layer}")
        ax.set_xlabel("query time (ms)")
        ax.set_ylabel("excess width (ms)\nreal - uniform null")
        ax.legend(fontsize=8)

    fig.suptitle(
        "Cross-session mean attention-width excess, CONSENSUS-ALIGNED clusters\n"
        "(single-session HVA models, seed=0, n=16 sessions; shaded = ±SEM across sessions)"
    )
    fig.tight_layout()
    out_png = os.path.join(OUT_DIR, "cross_session_width_excess_aligned_seed0_n16.png")
    fig.savefig(out_png, dpi=130)
    print(f"saved {out_png}")


if __name__ == "__main__":
    main()
