"""
Fixed-window mass-fraction analysis (per conversation record): the inverse of
scripts/plot_temporal_scale_window.py's coverage-window metric. Instead of
fixing a mass fraction and asking how wide a window is needed, this fixes a
window width (symmetric, centered on the query -- same convention as
mass_window_symmetric_per_query()) and asks what fraction of each query's
attention mass falls inside it -- src/attention.py's
mass_fraction_in_window_per_query().

Deliberately NOT aggregated across sessions (per conversation record: no
averaging -- each session plotted on its own, so session-to-session
variability is visible directly rather than smoothed out by a mean+SEM band
like the cross_session_*.py scripts do).

ADDITIVE ONLY: reads the already-saved attention_summary.npz per checkpoint
(no re-run of inference, no model/checkpoint needed) and writes NEW files
alongside the existing ones.

Per session: results/attention/<ckpt>_<session>/mass_fraction_window<W>ms_curve.png
  (per-head mass-fraction(query_time), one subplot per layer).
Combined (one figure per layer, one small-multiple panel per session, no
averaging): results/attention/mass_fraction_window<W>ms_per_session_seed0_n<N>_layer<L>.png

Usage:
    python scripts/plot_mass_fraction_fixed_window.py                # window = 50ms total (+/-25ms), all 16 sessions
    python scripts/plot_mass_fraction_fixed_window.py --window-ms 100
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
from attention import mass_fraction_in_window_per_query  # noqa: E402

OUT_DIR = os.path.join(HERE, "..", "results", "attention")
DEFAULT_PATTERN = os.path.join(OUT_DIR, "*_HVA_seed0_*", "attention_summary.npz")


def session_id_from_dirname(dirname: str) -> str:
    return dirname.split("_HVA_seed0_")[-1]


def plot_session_curve(frac, centers, window_ms, title, out_path):
    n_layers, n_heads, n_bins = frac.shape
    colors = plt.get_cmap("tab10").colors
    fig, axes = plt.subplots(n_layers, 1, figsize=(7, 4.0 * n_layers), squeeze=False)
    axes = axes[:, 0]
    for l, ax in zip(range(n_layers), axes):
        for h in range(n_heads):
            ax.plot(centers, frac[l, h] * 100, color=colors[h % len(colors)], marker="o", ms=2.5, label=f"head {h}")
        ax.set_ylim(-2, 102)
        ax.set_title(f"layer {l}", fontsize=9)
        ax.set_xlabel("query time (ms)")
        ax.set_ylabel(f"% of attention mass\nwithin ±{window_ms/2:.0f}ms")
        ax.legend(fontsize=7)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def plot_combined_grid(per_session, centers, layer, window_ms, out_path):
    sessions = sorted(per_session.keys())
    n = len(sessions)
    ncols = 4
    nrows = int(np.ceil(n / ncols))
    colors = plt.get_cmap("tab10").colors
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.4 * ncols, 2.6 * nrows), squeeze=False)
    for i, sid in enumerate(sessions):
        ax = axes[i // ncols][i % ncols]
        frac = per_session[sid][layer]  # (n_heads, n_bins)
        for h in range(frac.shape[0]):
            ax.plot(centers, frac[h] * 100, color=colors[h % len(colors)], lw=1.2, marker="o", ms=1.8, label=f"h{h}")
        ax.set_ylim(-2, 102)
        ax.set_title(sid, fontsize=8)
        ax.tick_params(labelsize=6)
        if i % ncols == 0:
            ax.set_ylabel("% mass in window", fontsize=7)
        if i // ncols == nrows - 1:
            ax.set_xlabel("query time (ms)", fontsize=7)
        if i == 0:
            ax.legend(fontsize=5.5, ncol=2, loc="lower right")
    for j in range(n, nrows * ncols):
        axes[j // ncols][j % ncols].axis("off")
    fig.suptitle(
        f"layer {layer}: % of attention mass within ±{window_ms/2:.0f}ms of query -- per session, NOT averaged",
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
        frac = mass_fraction_in_window_per_query(d["token_token_mean"], centers, args.window_ms)
        per_session[sid] = frac  # (n_layers, n_heads, n_bins)
        session_dir = os.path.dirname(p)
        np.savez(
            os.path.join(session_dir, f"mass_fraction_window{int(args.window_ms)}ms_summary.npz"),
            bin_centers=centers, window_ms=args.window_ms, mass_fraction=frac,
        )
        plot_session_curve(
            frac, centers, args.window_ms,
            f"session {sid} / HVA -- % attention mass within ±{args.window_ms/2:.0f}ms of query",
            os.path.join(session_dir, f"mass_fraction_window{int(args.window_ms)}ms_curve.png"),
        )
        print(f"  [{sid}] saved -> {session_dir}/mass_fraction_window{int(args.window_ms)}ms_curve.png")

    n_layers = next(iter(per_session.values())).shape[0]
    for l in range(n_layers):
        out_path = os.path.join(
            OUT_DIR, f"mass_fraction_window{int(args.window_ms)}ms_per_session_seed0_n{len(sessions)}_layer{l}.png"
        )
        plot_combined_grid(
            {sid: per_session[sid] for sid in sessions}, centers, l, args.window_ms, out_path
        )
        print(f"saved {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--window-ms", type=float, default=50.0, help="total symmetric window width in ms (default 50 = +/-25ms)")
    parser.add_argument("--pattern", default=DEFAULT_PATTERN)
    main(parser.parse_args())
