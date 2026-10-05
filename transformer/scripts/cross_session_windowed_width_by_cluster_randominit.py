"""
Random-init control version of scripts/cross_session_windowed_width_by_cluster.py
-- identical clustering method (consensus_align(), reused unmodified), same
9 sessions, same bin_ms/window settings, but reading the *_HVA_randinit0_buf250_*
(untrained-model) summaries instead of *_HVA_seed0_buf250_* (trained). This
is step 3 of 3 in the random-init control pipeline -- see conversation
record and scripts/make_random_init_checkpoints.py's docstring.

Interpretation: this plot should look flat/near-zero excess with no
reproducible cross-session shape, if the U-shaped pattern in the real
(trained) cross_session_windowed_width_by_cluster_seed0_buf250.png is
actually LEARNED rather than an artifact of the architecture + input
statistics alone. A similar-looking U-shape here would mean the real
result needs to be reinterpreted.

ADDITIVE ONLY: reads existing attention_width_windowed_summary.npz files
(scripts/plot_windowed_attention_width_randominit.py must be run first),
writes two new PNGs + one npz, touches nothing else -- never the real
(*_seed0_*) outputs.

Output:
  results/attention/cross_session_windowed_width_by_cluster_randinit0_buf250.png
  results/attention/cross_session_windowed_excess_by_cluster_randinit0_buf250.png
  results/attention/cross_session_windowed_width_by_cluster_randinit0_buf250.npz

Usage:
    python scripts/cross_session_windowed_width_by_cluster_randominit.py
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
from check_head_alignment import consensus_align  # noqa: E402
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../src')))
from script_utils import (
    session_id_from_dirname,
)

OUT_DIR = os.path.join(HERE, "..", "results", "attention")
PATTERN = os.path.join(OUT_DIR, "*_HVA_randinit0_buf250_*", "attention_width_windowed_summary.npz")

# Same layer-coded palette as the real (non-random-init) version of this
# script -- see scripts/cross_session_windowed_width_by_cluster.py's
# LAYER_CMAPS comment. Kept identical so the two figures are directly
# color-comparable panel for panel.
LAYER_CMAPS = [plt.cm.Blues, plt.cm.Oranges]


def cluster_colors(layer: int, n: int, lo: float = 0.15, hi: float = 0.95):
    cmap = LAYER_CMAPS[layer % len(LAYER_CMAPS)]
    return [cmap(x) for x in np.linspace(hi, lo, n)]


def load_sessions():
    paths = sorted(glob.glob(PATTERN))
    sessions = {}
    for p in paths:
        sid = session_id_from_dirname(os.path.basename(os.path.dirname(p)))
        sessions[sid] = np.load(p)
    return sessions


def plot_by_cluster(values_by_session, assignments_by_layer, bin_centers, n_heads, null_curve, ylabel, title, out_path):
    n_layers = len(assignments_by_layer)
    fig, axes = plt.subplots(n_layers, 1, figsize=(8, 4.2 * n_layers), squeeze=False)
    axes = axes[:, 0]
    sessions = list(values_by_session.keys())
    for layer, ax in enumerate(axes):
        assignments = assignments_by_layer[layer]
        clustered = {c: [] for c in range(n_heads)}
        for s in sessions:
            actual = values_by_session[s][layer]
            for head_i, cluster in enumerate(assignments[s]):
                clustered[cluster].append(actual[head_i])

        colors = cluster_colors(layer, n_heads)
        for c in range(n_heads):
            if not clustered[c]:
                continue
            arr = np.stack(clustered[c])
            mean = arr.mean(axis=0)
            sem = arr.std(axis=0, ddof=1) / np.sqrt(arr.shape[0]) if arr.shape[0] > 1 else np.zeros_like(mean)
            ax.plot(bin_centers, mean, marker="o", ms=3, color=colors[c], label=f"cluster {c} (n={arr.shape[0]} heads)")
            ax.fill_between(bin_centers, mean - sem, mean + sem, color=colors[c], alpha=0.2)

        if null_curve is not None:
            ax.plot(bin_centers, null_curve, color="black", ls="--", lw=1.3, label="windowed uniform-attention null")
        else:
            ax.axhline(0, color="black", ls="--", lw=1.3, label="windowed uniform-attention null (=0)")
        ax.set_title(f"layer {layer}")
        ax.set_xlabel("query time (ms)")
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=8)

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out_path}")


def main():
    sessions_data = load_sessions()
    sessions = sorted(sessions_data.keys())
    print(f"{len(sessions)} random-init sessions with windowed summaries: {sessions}")
    if not sessions:
        print("no attention_width_windowed_summary.npz files found under *_HVA_randinit0_buf250_* -- "
              "run scripts/make_random_init_checkpoints.py, then scripts/plot_attention.py on each, "
              "then scripts/plot_windowed_attention_width_randominit.py first")
        return

    excess_by_session = {s: sessions_data[s]["excess_windowed"] for s in sessions}
    width_by_session = {s: sessions_data[s]["width_windowed"] for s in sessions}
    bin_centers = sessions_data[sessions[0]]["bin_centers_display"]
    null_curve = sessions_data[sessions[0]]["null_windowed"]
    n_layers, n_heads, n_bins = excess_by_session[sessions[0]].shape

    assignments_by_layer = []
    for layer in range(n_layers):
        assignments, _, n_iter = consensus_align(excess_by_session, layer, n_heads)
        n_identity = sum(1 for s in sessions if assignments[s] == tuple(range(n_heads)))
        print(f"layer {layer}: consensus (on windowed excess) converged in {n_iter} iter(s), "
              f"identity permutation held for {n_identity}/{len(sessions)} sessions")
        for s in sessions:
            print(f"    {s}: {assignments[s]}")
        assignments_by_layer.append(assignments)

    plot_by_cluster(
        excess_by_session, assignments_by_layer, bin_centers, n_heads, null_curve=None,
        ylabel="windowed excess width (ms)\nrandom-init - windowed uniform null",
        title="Windowed (+/-125ms) attention width EXCESS, grouped by consensus-matched head cluster\n"
              f"(RANDOM-INIT / untrained, HVA, buf250, n={len(sessions)} sessions; shaded = ±SEM across sessions within cluster)",
        out_path=os.path.join(OUT_DIR, "cross_session_windowed_excess_by_cluster_randinit0_buf250.png"),
    )
    plot_by_cluster(
        width_by_session, assignments_by_layer, bin_centers, n_heads, null_curve=null_curve,
        ylabel="windowed attention width (ms)",
        title="Windowed (+/-125ms) attention width, grouped by consensus-matched head cluster\n"
              f"(RANDOM-INIT / untrained, HVA, buf250, n={len(sessions)} sessions; clustering derived from excess curves, shaded = ±SEM across sessions)",
        out_path=os.path.join(OUT_DIR, "cross_session_windowed_width_by_cluster_randinit0_buf250.png"),
    )

    np.savez(
        os.path.join(OUT_DIR, "cross_session_windowed_width_by_cluster_randinit0_buf250.npz"),
        sessions=np.array(sessions), bin_centers=bin_centers,
        **{f"layer{l}_assignments": np.array([assignments_by_layer[l][s] for s in sessions]) for l in range(n_layers)},
    )


if __name__ == "__main__":
    main()
