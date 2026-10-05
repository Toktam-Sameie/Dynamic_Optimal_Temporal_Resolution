"""
Fixed-window RAW mass-sum analysis for the QK-norm, no-softmax model
(src/model_qknorm.py, scripts/train_qknorm_attention.py, attention_summary.npz
under results/attention/*_HVA_seed0_qknorm_*/) -- per conversation record.

This is the no-softmax counterpart of scripts/plot_mass_fraction_fixed_window.py.
That script's metric only makes sense for softmax attention, where dividing
by the row total is what "fraction of attention mass" means -- but qknorm's
attn_maps are never normalized to sum to 1 per query (they're signed,
unbounded cosine similarities scaled by a learned per-head temperature), so
dividing by the row total would silently impose a softmax-style
renormalization the model itself never does. Per conversation record: for
this architecture, just SUM the raw attention weights inside the window --
do NOT divide by the total. See src/attention.py's
mass_sum_in_window_per_query() for the exact computation.

Also per conversation record: restrict to queries from 5ms to 245ms (the
qknorm extraction's full bin range, bin centers 5,15,...,245 at BIN_MS=10 --
so this covers every bin, but the bound is applied explicitly rather than
assumed), with a window of 10ms total (+/-5ms) centered on the query. At
this bin resolution (10ms bins, 5ms radius) that window only ever contains
the query's OWN time bin -- neighboring bins are a full 10ms away, outside
the +/-5ms radius -- so this is deliberately a narrow, near-diagonal probe,
not a smoothed/coverage-style window like the wider ones used for the
softmax baseline.

Computed strictly per (session, layer, head) first; heads are only
averaged together afterward, both for the per-session plot (a "head mean"
line added alongside the individual heads) and for the cross-session
combined summary (mean +/- SEM over sessions of the per-session head
average) -- per conversation record on the required aggregation order.
Note qknorm is 4 layers x 1 head each (see src/model_qknorm.py docstring),
so "averaging over heads" is trivial here (n_heads=1) but is still computed
generically for consistency with the softmax-baseline pipeline.

ADDITIVE ONLY: reads the already-saved attention_summary.npz per checkpoint
(no re-run of inference, no model/checkpoint needed) and writes NEW files
alongside the existing ones.

Per session: results/attention/<ckpt>_<session>/mass_sum_window<W>ms_qknorm_curve.png
Combined, per layer, across all sessions (head-averaged, mean +/- SEM):
  results/attention/mass_sum_window<W>ms_qknorm_seed0_n<N>_layer<L>.png

Usage:
    python scripts/plot_mass_sum_window_qknorm.py                       # window=10ms, query 5-245ms, all qknorm sessions
    python scripts/plot_mass_sum_window_qknorm.py --window-ms 20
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
from attention import mass_sum_in_window_per_query  # noqa: E402

OUT_DIR = os.path.join(HERE, "..", "results", "attention")
DEFAULT_PATTERN = os.path.join(OUT_DIR, "*_HVA_seed0_qknorm_*", "attention_summary.npz")


def session_id_from_dirname(dirname: str) -> str:
    return dirname.split("_HVA_seed0_qknorm_")[-1]


def plot_session_curve(mass_sum, centers, window_ms, title, out_path):
    n_layers, n_heads, n_bins = mass_sum.shape
    colors = plt.get_cmap("tab10").colors
    fig, axes = plt.subplots(n_layers, 1, figsize=(7, 3.6 * n_layers), squeeze=False)
    axes = axes[:, 0]
    for l, ax in zip(range(n_layers), axes):
        for h in range(n_heads):
            ax.plot(centers, mass_sum[l, h], color=colors[h % len(colors)], marker="o", ms=2.5, label=f"head {h}")
        if n_heads > 1:
            ax.plot(centers, mass_sum[l].mean(axis=0), color="k", lw=2, ls="--", label="head mean")
        ax.axhline(0, color="gray", lw=0.6)
        ax.set_title(f"layer {l}", fontsize=9)
        ax.set_xlabel("query time (ms)")
        ax.set_ylabel(f"raw attn weight sum\nwithin ±{window_ms/2:.0f}ms (no softmax)")
        ax.legend(fontsize=7)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def plot_cross_session_summary(per_session_headmean, centers, window_ms, out_path_pattern, n_layers):
    """per_session_headmean: {sid: (n_layers, n_bins)} array, already averaged over heads."""
    sessions = sorted(per_session_headmean.keys())
    stacked = np.stack([per_session_headmean[sid] for sid in sessions], axis=0)  # (n_sessions, n_layers, n_bins)
    for l in range(n_layers):
        vals = stacked[:, l, :]  # (n_sessions, n_bins)
        mean = np.nanmean(vals, axis=0)
        sem = np.nanstd(vals, axis=0) / np.sqrt(np.sum(~np.isnan(vals), axis=0))
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(centers, mean, color="C0", lw=2)
        ax.fill_between(centers, mean - sem, mean + sem, color="C0", alpha=0.25)
        ax.axhline(0, color="gray", lw=0.6)
        ax.set_xlabel("query time (ms)")
        ax.set_ylabel(f"raw attn weight sum within ±{window_ms/2:.0f}ms\n(head-averaged, mean ± SEM over sessions)")
        ax.set_title(f"layer {l} -- QK-norm no-softmax, n={len(sessions)} sessions", fontsize=10)
        fig.tight_layout()
        out_path = out_path_pattern.format(layer=l)
        fig.savefig(out_path, dpi=140)
        plt.close(fig)
        print(f"saved {out_path}")


def main(args):
    paths = sorted(glob.glob(args.pattern))
    sessions = [session_id_from_dirname(os.path.basename(os.path.dirname(p))) for p in paths]
    print(f"{len(paths)} qknorm attention_summary.npz files: {sessions}")

    per_session_headmean = {}
    n_layers = None
    for p, sid in zip(paths, sessions):
        d = np.load(p)
        centers = d["bin_centers"]
        mass_sum = mass_sum_in_window_per_query(
            d["token_token_mean"], centers, args.window_ms,
            query_min_ms=args.query_min_ms, query_max_ms=args.query_max_ms,
        )  # (n_layers, n_heads, n_bins)
        n_layers = mass_sum.shape[0]
        session_dir = os.path.dirname(p)
        np.savez(
            os.path.join(session_dir, f"mass_sum_window{int(args.window_ms)}ms_qknorm_summary.npz"),
            bin_centers=centers, window_ms=args.window_ms,
            query_min_ms=args.query_min_ms, query_max_ms=args.query_max_ms,
            mass_sum=mass_sum,
        )
        plot_session_curve(
            mass_sum, centers, args.window_ms,
            f"session {sid} / HVA -- QK-norm no-softmax raw attn weight sum within ±{args.window_ms/2:.0f}ms of query",
            os.path.join(session_dir, f"mass_sum_window{int(args.window_ms)}ms_qknorm_curve.png"),
        )
        print(f"  [{sid}] saved -> {session_dir}/mass_sum_window{int(args.window_ms)}ms_qknorm_curve.png")
        per_session_headmean[sid] = mass_sum.mean(axis=1)  # average over heads -> (n_layers, n_bins)

    out_pattern = os.path.join(
        OUT_DIR, f"mass_sum_window{int(args.window_ms)}ms_qknorm_seed0_n{len(sessions)}_layer{{layer}}.png"
    )
    plot_cross_session_summary(per_session_headmean, centers, args.window_ms, out_pattern, n_layers)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--window-ms", type=float, default=10.0, help="total symmetric window width in ms (default 10 = ±5ms)")
    parser.add_argument("--query-min-ms", type=float, default=5.0)
    parser.add_argument("--query-max-ms", type=float, default=245.0)
    parser.add_argument("--pattern", default=DEFAULT_PATTERN)
    main(parser.parse_args())
