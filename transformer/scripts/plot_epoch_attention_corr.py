"""
Plots the per-epoch attn-vs-ACF-pattern correlation curves produced by
scripts/train_epoch_attention_corr.py: one figure per session, one subplot
per layer, one line per head, x-axis = training epoch, y-axis = Pearson
correlation between that (layer, head)'s windowed attention-width-excess
curve at that epoch and the paper's digitized ACF/timescale pattern.

ADDITIVE ONLY: reads results/*_epochcorr_attn_corr.json files, writes one
png per session next to them.

Usage:
    python scripts/plot_epoch_attention_corr.py
"""
import glob
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(__file__)
RESULTS_DIR = os.path.join(HERE, "..", "results")
PATTERN = os.path.join(RESULTS_DIR, "*_epochcorr_attn_corr.json")

# Same layer-color convention as scripts/cross_session_windowed_width_by_cluster.py
# (layer 0 = blues, layer 1 = oranges) so this figure reads layer identity the
# same way as the other cross-session figures. Within a layer, head 0 gets the
# darkest shade, the last head the lightest.
LAYER_CMAPS = [plt.cm.Blues, plt.cm.Oranges]


def head_colors(layer, n, lo=0.15, hi=0.95):
    cmap = LAYER_CMAPS[layer % len(LAYER_CMAPS)]
    return [cmap(x) for x in np.linspace(hi, lo, n)]


def session_id_from_filename(path):
    name = os.path.basename(path)
    return name.split("_HVA_")[0]


def main():
    paths = sorted(glob.glob(PATTERN))
    print(f"{len(paths)} epoch-attn-corr files found: {paths}")

    for p in paths:
        with open(p) as f:
            data = json.load(f)
        n_layers, n_heads = data["n_layers"], data["n_heads"]
        rows = data["rows"]
        epochs = [r["epoch"] for r in rows]
        session_id = session_id_from_filename(p)

        fig, axes = plt.subplots(n_layers, 1, figsize=(6.5, 2.8 * n_layers), squeeze=False)
        for layer in range(n_layers):
            ax = axes[layer][0]
            ax.axhline(0, color="black", linestyle="--", linewidth=1.0)
            colors = head_colors(layer, n_heads)
            for head in range(n_heads):
                y = [r["correlation"][layer][head] for r in rows]
                ax.plot(epochs, y, color=colors[head], marker="o", markersize=2.5, label=f"head {head}")
            ax.set_title(f"layer {layer}", fontsize=9)
            ax.set_xlabel("epoch")
            ax.set_ylabel("corr(attn excess curve,\nACF pattern)")
            ax.set_ylim(-1.05, 1.05)
            ax.legend(fontsize=7, loc="upper right")
        fig.suptitle(f"session {session_id} -- attn-vs-ACF-pattern correlation over training", fontsize=10)
        fig.tight_layout()
        out_path = p.replace(".json", ".png")
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  [{session_id}] saved -> {out_path}")


if __name__ == "__main__":
    main()
