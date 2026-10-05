"""
Backfill derived attention plots for attention_summary.npz files saved
before those plots existed (see scripts/plot_attention.py's plot_lag_curve /
plot_attention_width_curve, src/attention.py's attention_vs_lag /
attention_width_per_query).

Reads the already-saved .npz directly -- no checkpoint, model, or inference
needed, so this is cheap and doesn't touch the training jobs. lag_weight etc.
were already saved by the original run; attention_width_per_query is
recomputed here from token_token_mean (which was always saved), since older
runs predate that function.

Usage:
    python scripts/plot_lag_from_summary.py                  # all existing runs
    python scripts/plot_lag_from_summary.py "results/attention/*HVA*/attention_summary.npz"
"""
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from plot_attention import plot_lag_curve, plot_attention_width_curve, plot_attention_width_excess_curve  # noqa: E402
from attention import attention_width_per_query, attention_width_excess  # noqa: E402

HERE = os.path.dirname(__file__)
DEFAULT_PATTERN = os.path.join(HERE, "..", "results", "attention", "*", "attention_summary.npz")

LAG_KEYS = ["lag_values", "lag_weight", "mean_abs_lag", "median_lag", "mass_interval_80"]


def main():
    pattern = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_PATTERN
    paths = sorted(glob.glob(pattern))
    if not paths:
        print(f"no attention_summary.npz found matching {pattern}")
        return
    for p in paths:
        d = np.load(p)
        session_dir = os.path.dirname(p)
        run_label = os.path.basename(session_dir)

        lag_result = {k: d[k] for k in LAG_KEYS}
        lag_out = os.path.join(session_dir, "lag_attention_curve.png")
        plot_lag_curve(lag_result, run_label, lag_out)
        print(f"saved {lag_out}")

        width = attention_width_per_query(d["token_token_mean"], d["bin_centers"])
        width_out = os.path.join(session_dir, "attention_width_curve.png")
        plot_attention_width_curve(width, d["bin_centers"], run_label, width_out)
        print(f"saved {width_out}")

        excess = attention_width_excess(width, d["bin_centers"])
        excess_out = os.path.join(session_dir, "attention_width_excess_curve.png")
        plot_attention_width_excess_curve(excess, d["bin_centers"], run_label, excess_out)
        print(f"saved {excess_out}")


if __name__ == "__main__":
    main()
