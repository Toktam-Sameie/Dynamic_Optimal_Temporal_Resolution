"""
Cross-session aggregate of scripts/logreg_windowed_temporal_scale.py's
per-query-time weight-importance-vs-lag curves -- the logistic-regression
control counterpart to cross_session_windowed_width_by_cluster.py (real
Transformer) and its _randominit.py sibling. No head-clustering needed here
(a linear model has no heads) -- just mean +/- SEM across sessions.

Interpretation: if logistic regression, despite comparable decoding
accuracy, shows a flat/non-U-shaped width-vs-query-time curve here, that
supports "the U-shape is not just whatever any accurate-enough classifier
looks like" -- see conversation record.

ADDITIVE ONLY: reads existing *_logreg_windowed.npz files, writes one new
png + npz.

Output:
  results/logreg_windowed/cross_session_logreg_windowed_width.png
  results/logreg_windowed/cross_session_logreg_windowed_width.npz

Usage:
    python scripts/cross_session_logreg_windowed.py
"""
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(__file__)
OUT_DIR = os.path.join(HERE, "..", "results", "logreg_windowed")


def main():
    paths = sorted(glob.glob(os.path.join(OUT_DIR, "*_HVA_logreg_windowed.npz")))
    sessions = [os.path.basename(p).split("_HVA_")[0] for p in paths]
    print(f"{len(sessions)} sessions: {sessions}")
    if not sessions:
        print("no *_logreg_windowed.npz files found -- run scripts/logreg_windowed_temporal_scale.py first")
        return

    data = [np.load(p) for p in paths]
    query_times = data[0]["query_times"]
    bin_centers = data[0]["bin_centers"]
    width = np.stack([d["width_per_query"] for d in data])  # (n_sessions, n_query)
    acc = np.stack([d["acc_per_query"] for d in data])

    # Geometric null: the weighted-mean-|lag| a decoder with ZERO real temporal
    # structure (uniform |coefficient| across the window) would show, purely
    # from window geometry -- same logic as plot_windowed_attention_width.py's
    # null for attention. The window here is always the full, untruncated
    # +/-125ms (buf250 buffered domain), so this null is a single constant,
    # not query-time-dependent. Subtracting it is essential: comparing RAW
    # width directly to the Transformer's null-corrected EXCESS width
    # overstates how similar the two look (see conversation record -- this
    # was caught and fixed after an initial mistaken "same pattern" claim).
    null_width = float(np.mean(np.abs(bin_centers)))
    excess = width - null_width  # (n_sessions, n_query)

    width_mean = width.mean(axis=0)
    width_sem = width.std(axis=0, ddof=1) / np.sqrt(width.shape[0])
    excess_mean = excess.mean(axis=0)
    excess_sem = excess.std(axis=0, ddof=1) / np.sqrt(excess.shape[0])
    acc_mean = acc.mean(axis=0)
    acc_sem = acc.std(axis=0, ddof=1) / np.sqrt(acc.shape[0])
    print(f"geometric null: {null_width:.2f} ms")
    print(f"excess peak-to-trough swing: {excess_mean.max() - excess_mean.min():.2f} ms "
          f"(compare to the real Transformer's ~35-40ms swing in cross_session_windowed_excess_by_cluster_seed0_buf250.png)")

    fig, axes = plt.subplots(2, 1, figsize=(7, 7))
    ax = axes[0]
    ax.plot(query_times, excess_mean, marker="o", color="tab:purple")
    ax.fill_between(query_times, excess_mean - excess_sem, excess_mean + excess_sem, alpha=0.25, color="tab:purple")
    ax.axhline(0, color="black", ls="--", lw=1.3, label=f"geometric null (={null_width:.1f}ms raw width)")
    ax.set_xlabel("query time (ms)")
    ax.set_ylabel("windowed excess width (ms)\nlogreg width - geometric null")
    ax.set_title(f"Logistic-regression windowed excess width vs. query time\n(n={len(sessions)} sessions, shaded=SEM) -- "
                 f"compare MAGNITUDE, not just shape, to the real Transformer's excess plot (~35-40ms swing here is ~{excess_mean.max()-excess_mean.min():.0f}ms)")
    ax.legend(fontsize=8)

    ax2 = axes[1]
    ax2.plot(query_times, acc_mean, marker="o", color="tab:gray")
    ax2.fill_between(query_times, acc_mean - acc_sem, acc_mean + acc_sem, alpha=0.25, color="tab:gray")
    ax2.axhline(1 / 81, color="black", ls="--", lw=1, label="chance (1/81)")
    ax2.set_xlabel("query time (ms)")
    ax2.set_ylabel("test accuracy\n(within-window logreg)")
    ax2.legend()

    fig.tight_layout()
    out_png = os.path.join(OUT_DIR, "cross_session_logreg_windowed_width.png")
    fig.savefig(out_png, dpi=140, bbox_inches="tight")
    print(f"saved {out_png}")

    np.savez(
        os.path.join(OUT_DIR, "cross_session_logreg_windowed_width.npz"),
        sessions=np.array(sessions), query_times=query_times,
        null_width=null_width, width_mean=width_mean, width_sem=width_sem,
        excess_mean=excess_mean, excess_sem=excess_sem,
        acc_mean=acc_mean, acc_sem=acc_sem,
    )


if __name__ == "__main__":
    main()
