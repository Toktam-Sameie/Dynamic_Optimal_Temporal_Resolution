"""
Per-session (NOT averaged) version of the coverage-window temporal-scale
metric at a specific mass fraction (per conversation record, default 40%):
for each query time bin, the shortest symmetric window (centered on the
query, ACF-style) that captures that fraction of the query's attention mass
-- src/attention.py's mass_window_symmetric_per_query().

scripts/plot_temporal_scale_window.py already computes this (at mass_frac
0.6 by default) but immediately head-averages and aggregates mean+/-SEM
across sessions in its cross-session output. This script skips aggregation
entirely: one plot per session with all 4 heads as separate lines, so
session-to-session variability is visible directly, plus a combined
small-multiples grid (one panel per session, still not averaged).

ADDITIVE ONLY: reads the already-saved attention_summary.npz per checkpoint
(no re-run of inference needed), writes NEW files, does not touch
mass_window_summary.npz (which is fixed at mass_frac=0.6) or any existing
plot.

Per session: results/attention/<ckpt>_<session>/mass_window_frac<P>_curve.png
Combined: results/attention/mass_window_frac<P>_per_session_seed0_n<N>_layer<L>.png

Usage:
    python scripts/plot_mass_window_fixed_frac_per_session.py                 # 40% mass, all 16 sessions
    python scripts/plot_mass_window_fixed_frac_per_session.py --mass-frac 0.4
"""
import argparse
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from attention import mass_window_symmetric_per_query  # noqa: E402

OUT_DIR = os.path.join(HERE, "..", "results", "attention")
DEFAULT_PATTERN = os.path.join(OUT_DIR, "*_HVA_seed0_*", "attention_summary.npz")


def session_id_from_dirname(dirname: str) -> str:
    return dirname.split("_HVA_seed0_")[-1]


def plot_session_curve(window_ms, centers, mass_frac, title, out_path):
    n_layers, n_heads, n_bins = window_ms.shape
    colors = plt.get_cmap("tab10").colors
    fig, axes = plt.subplots(n_layers, 1, figsize=(7, 4.0 * n_layers), squeeze=False)
    axes = axes[:, 0]
    for l, ax in zip(range(n_layers), axes):
        for h in range(n_heads):
            ax.plot(centers, window_ms[l, h], color=colors[h % len(colors)], marker="o", ms=2.5, label=f"head {h}")
        ax.set_title(f"layer {l}", fontsize=9)
        ax.set_xlabel("query time (ms)")
        ax.set_ylabel(f"window width (ms)\nfor {int(mass_frac*100)}% mass")
        ax.legend(fontsize=7)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def plot_combined_grid(per_session, centers, layer, mass_frac, out_path):
    sessions = sorted(per_session.keys())
    n = len(sessions)
    ncols = 4
    nrows = int(np.ceil(n / ncols))
    colors = plt.get_cmap("tab10").colors
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.4 * ncols, 2.6 * nrows), squeeze=False)
    # shared y-limit across the grid so panel-to-panel comparison isn't distorted by autoscale
    all_vals = np.concatenate([per_session[sid][layer].ravel() for sid in sessions])
    all_vals = all_vals[~np.isnan(all_vals)]
    ylo, yhi = 0, np.nanpercentile(all_vals, 99) * 1.08 if all_vals.size else 1
    for i, sid in enumerate(sessions):
        ax = axes[i // ncols][i % ncols]
        w = per_session[sid][layer]  # (n_heads, n_bins)
        for h in range(w.shape[0]):
            ax.plot(centers, w[h], color=colors[h % len(colors)], lw=1.2, marker="o", ms=1.8, label=f"h{h}")
        ax.set_ylim(ylo, yhi)
        ax.set_title(sid, fontsize=8)
        ax.tick_params(labelsize=6)
        if i % ncols == 0:
            ax.set_ylabel("window (ms)", fontsize=7)
        if i // ncols == nrows - 1:
            ax.set_xlabel("query time (ms)", fontsize=7)
        if i == 0:
            ax.legend(fontsize=5.5, ncol=2, loc="upper right")
    for j in range(n, nrows * ncols):
        axes[j // ncols][j % ncols].axis("off")
    fig.suptitle(
        f"layer {layer}: symmetric window needed for {int(mass_frac*100)}% of attention mass -- per session, NOT averaged",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def main(args):
    paths = sorted(p for p in glob.glob(args.pattern) if "multisession" not in p)
    sessions = [session_id_from_dirname(os.path.basename(os.path.dirname(p))) for p in paths]
    print(f"{len(paths)} attention_summary.npz files: {sessions}")

    per_session = {}
    centers = None
    for p, sid in zip(paths, sessions):
        d = np.load(p)
        centers = d["bin_centers"]
        sym = mass_window_symmetric_per_query(d["token_token_mean"], centers, mass_frac=args.mass_frac)
        per_session[sid] = sym["window_ms"]  # (n_layers, n_heads, n_bins)
        session_dir = os.path.dirname(p)
        pct = int(round(args.mass_frac * 100))
        np.savez(
            os.path.join(session_dir, f"mass_window_frac{pct}_summary.npz"),
            bin_centers=centers, mass_frac=args.mass_frac, window_symmetric_ms=sym["window_ms"],
        )
        plot_session_curve(
            per_session[sid], centers, args.mass_frac,
            f"session {sid} / HVA -- symmetric window for {pct}% attention mass",
            os.path.join(session_dir, f"mass_window_frac{pct}_curve.png"),
        )
        print(f"  [{sid}] saved -> {session_dir}/mass_window_frac{pct}_curve.png")

    n_layers = next(iter(per_session.values())).shape[0]
    pct = int(round(args.mass_frac * 100))
    for l in range(n_layers):
        out_path = os.path.join(
            OUT_DIR, f"mass_window_frac{pct}_per_session_seed0_n{len(sessions)}_layer{l}.png"
        )
        plot_combined_grid({sid: per_session[sid] for sid in sessions}, centers, l, args.mass_frac, out_path)
        print(f"saved {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mass-frac", type=float, default=0.4)
    parser.add_argument("--pattern", default=DEFAULT_PATTERN)
    main(parser.parse_args())
