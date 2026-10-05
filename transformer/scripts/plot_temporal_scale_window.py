"""
Coverage-window temporal-scale metric (see conversation record): per query
time bin, the shortest window of key time that captures a given fraction of
that query's attention mass (default 60%) -- src/attention.py's
mass_window_per_query() (window free to sit off-center) and
mass_window_symmetric_per_query() (window forced centered on the query,
ACF-style). A quantile/coverage-based alternative to
attention_width_per_query()'s weighted-mean-|lag|, less sensitive to a thin
long tail dragging the mean, and closer in spirit to how a decay timescale
is usually reported for autocorrelation.

ADDITIVE ONLY: reads the already-saved attention_summary.npz per checkpoint
(no re-run of inference, no model/checkpoint needed) and writes NEW files
alongside the existing ones -- nothing from the width-excess /
head-alignment / firing-rate-confound analyses is modified or overwritten,
so all of them stay directly comparable side by side.

Per session: results/attention/<ckpt>_<session>/mass_window_curve.png
  (per-head window_ms(query_time), both window definitions, one subplot per
  layer) + mass_window_summary.npz (raw arrays for later use).
Cross-session (head-averaged within layer, mean +/- SEM across the 16
single-session HVA models -- same head-averaging choice as
check_firing_rate_confound.py, for the same reason: sidesteps the head-index
cross-session alignment problem from scripts/check_head_alignment.py rather
than re-solving it here):
  results/attention/cross_session_mass_window_seed0_n16.png

Usage:
    python scripts/plot_temporal_scale_window.py                 # all 16 single-session HVA summaries
    python scripts/plot_temporal_scale_window.py --mass-frac 0.6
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
from attention import mass_window_per_query, mass_window_symmetric_per_query  # noqa: E402

OUT_DIR = os.path.join(HERE, "..", "results", "attention")
DEFAULT_PATTERN = os.path.join(OUT_DIR, "*_HVA_seed0_*", "attention_summary.npz")


def session_id_from_dirname(dirname: str) -> str:
    return dirname.split("_HVA_seed0_")[-1]


def plot_session_curve(window_free, window_sym, offset, centers, mass_frac, title, out_path):
    n_layers, n_heads, n_bins = window_free.shape
    colors = plt.get_cmap("tab10").colors
    fig, axes = plt.subplots(n_layers, 2, figsize=(13, 4.2 * n_layers), squeeze=False)
    for l in range(n_layers):
        ax = axes[l][0]
        for h in range(n_heads):
            c = colors[h % len(colors)]
            ax.plot(centers, window_free[l, h], color=c, marker="o", ms=2.5, label=f"head {h} (free)")
            ax.plot(centers, window_sym[l, h], color=c, marker="o", ms=2.5, ls="--", alpha=0.6, label=f"head {h} (centered)")
        ax.set_title(f"layer {l}: {int(mass_frac*100)}%-mass window length", fontsize=9)
        ax.set_xlabel("query time (ms)"); ax.set_ylabel("window length (ms)")
        ax.legend(fontsize=6, ncol=2)

        ax2 = axes[l][1]
        ax2.axhline(0, color="black", ls="--", lw=1)
        for h in range(n_heads):
            ax2.plot(centers, offset[l, h], color=colors[h % len(colors)], marker="o", ms=2.5, label=f"head {h}")
        ax2.set_title(f"layer {l}: free-window center offset from query\n(0 = centered, + = skewed later, - = skewed earlier)", fontsize=9)
        ax2.set_xlabel("query time (ms)"); ax2.set_ylabel("offset (ms)")
        ax2.legend(fontsize=6)
    fig.suptitle(title, fontsize=10)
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
        free = mass_window_per_query(d["token_token_mean"], centers, mass_frac=args.mass_frac)
        sym = mass_window_symmetric_per_query(d["token_token_mean"], centers, mass_frac=args.mass_frac)
        per_session[sid] = {
            "window_free": free["window_ms"], "offset": free["window_center_offset_ms"],
            "window_sym": sym["window_ms"],
        }
        session_dir = os.path.dirname(p)
        np.savez(
            os.path.join(session_dir, "mass_window_summary.npz"),
            bin_centers=centers, mass_frac=args.mass_frac,
            window_free_ms=free["window_ms"], window_center_offset_ms=free["window_center_offset_ms"],
            window_symmetric_ms=sym["window_ms"],
        )
        plot_session_curve(
            per_session[sid]["window_free"], per_session[sid]["window_sym"], per_session[sid]["offset"], centers,
            args.mass_frac, f"session {sid} / HVA -- {int(args.mass_frac*100)}%-mass temporal-scale window",
            os.path.join(session_dir, "mass_window_curve.png"),
        )
        print(f"  [{sid}] saved -> {session_dir}/mass_window_curve.png, mass_window_summary.npz")

    # cross-session aggregate, head-averaged within layer (see module docstring for why)
    n_layers = per_session[sessions[0]]["window_free"].shape[0]
    fig, axes = plt.subplots(n_layers, 1, figsize=(8, 4.2 * n_layers), squeeze=False)
    axes = axes[:, 0]
    for l, ax in zip(range(n_layers), axes):
        free_stack = np.stack([np.nanmean(per_session[s]["window_free"][l], axis=0) for s in sessions])
        sym_stack = np.stack([np.nanmean(per_session[s]["window_sym"][l], axis=0) for s in sessions])
        for arr, label, color in [(free_stack, "shortest window (free to sit off-center)", "#b5504a"),
                                    (sym_stack, "shortest window (centered on query, ACF-style)", "#35618f")]:
            m = np.nanmean(arr, axis=0)
            sem = np.nanstd(arr, axis=0, ddof=1) / np.sqrt(np.sum(~np.isnan(arr), axis=0))
            ax.plot(centers, m, marker="o", ms=3, color=color, label=label)
            ax.fill_between(centers, m - sem, m + sem, alpha=0.2, color=color)
        ax.set_title(f"layer {l}")
        ax.set_xlabel("query time (ms)"); ax.set_ylabel(f"{int(args.mass_frac*100)}%-mass window length (ms)")
        ax.legend(fontsize=8)
    fig.suptitle(
        f"Cross-session {int(args.mass_frac*100)}%-mass temporal-scale window "
        f"(single-session HVA models, seed=0, n={len(sessions)} sessions, head-averaged; shaded=+/-SEM across sessions)"
    )
    fig.tight_layout()
    out_png = os.path.join(OUT_DIR, f"cross_session_mass_window_seed0_n{len(sessions)}.png")
    fig.savefig(out_png, dpi=130)
    print(f"saved {out_png}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--pattern", default=DEFAULT_PATTERN)
    p.add_argument("--mass-frac", type=float, default=0.6)
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
