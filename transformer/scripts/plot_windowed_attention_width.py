"""
Windowed attention-width analysis (per session, per head -- NOT the
mass-window-fraction family of scripts, and NOT combined/aggregated across
heads or sessions).

This is attention_width_windowed_per_query() / attention_width_windowed_excess()
(src/attention.py): the same attention-weighted-mean-|lag| metric as the
original attention_width_per_query()/attention_width_excess() (all attention
weights, not a mass threshold), but each query only looks at a fixed
symmetric +/-125ms window (250ms total) of keys around itself, instead of
the query's whole row across the full binned domain.

Requires buf250 data: a query at query_time=0 needs real key data from
-125ms to +125ms to fill its window symmetrically (125ms before, 125ms
after) -- that -125..0 half only exists in a buffered extraction. Only
sessions with a buf250 REAL (non-shuffled) attention_summary.npz already on
disk are used; output is sliced to the current-trial query range [0, 250)ms
only, even though the underlying token_token_mean spans the full buffered
domain.

ADDITIVE ONLY: reads existing attention_summary.npz files (already saved by
scripts/plot_attention.py, no rerun of inference/extraction), writes new
plots + a windowed-summary npz per session. Heads are plotted separately
(one color per head, all 4 heads on the same axes) but never averaged or
consensus-clustered together -- and sessions are never combined into a
cross-session average either. One figure per session.

Output per real buf250 session, under results/attention/<dirname>/:
  - attention_width_windowed_curve.png
  - attention_width_windowed_excess_curve.png
  - attention_width_windowed_summary.npz (width_windowed, excess_windowed,
    bin_centers_display, window_radius_ms)

Usage:
    python scripts/plot_windowed_attention_width.py
"""
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from attention import attention_width_windowed_excess, attention_width_windowed_per_query  # noqa: E402
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../src')))
from script_utils import (
    session_id_from_dirname,
)

OUT_DIR = os.path.join(HERE, "..", "results", "attention")
WINDOW_RADIUS_MS = 125.0
DISPLAY_LO_MS, DISPLAY_HI_MS = 0.0, 250.0


def session_dirs():
    """Every results/attention/<...>_HVA_seed0_buf250_<...> dir that is a
    REAL single-session checkpoint -- excludes shuffledlabels, shuffledspikes,
    and multisession dirs, matching the same real-condition/buf250 filter
    used elsewhere (e.g. cross_session_width_excess_final.py's PATTERN,
    export_dashboard_data.py's real-condition coverage)."""
    pattern = os.path.join(OUT_DIR, "*_HVA_seed0_buf250_*")
    dirs = sorted(glob.glob(pattern))
    return [
        d for d in dirs
        if "shuffledlabels" not in os.path.basename(d)
        and "shuffledspikes" not in os.path.basename(d)
        and "multisession" not in os.path.basename(d)
    ]


def plot_curve(values, bin_centers_display, null_line, title, ylabel, out_path):
    n_layers, n_heads, _ = values.shape
    colors = plt.cm.tab10.colors
    fig, axes = plt.subplots(n_layers, 1, figsize=(6.5, 2.8 * n_layers), squeeze=False)
    for l in range(n_layers):
        ax = axes[l][0]
        if null_line is not None:
            ax.plot(bin_centers_display, null_line, color="black", linestyle="--", linewidth=1.3,
                     label="windowed uniform-attention null")
        else:
            ax.axhline(0, color="black", linestyle="--", linewidth=1.3, label="windowed uniform-attention null (=0)")
        for h in range(n_heads):
            ax.plot(bin_centers_display, values[l, h], color=colors[h % len(colors)],
                     marker="o", markersize=2.5, label=f"head {h}")
        ax.set_title(f"layer {l}", fontsize=9)
        ax.set_xlabel("query time (ms)")
        ax.set_ylabel(ylabel)
        ax.set_xlim(DISPLAY_LO_MS, DISPLAY_HI_MS)
        ax.legend(fontsize=7, loc="upper right")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    dirs = session_dirs()
    print(f"{len(dirs)} real buf250 sessions found: {[session_id_from_dirname(os.path.basename(d)) for d in dirs]}")

    for d in dirs:
        dirname = os.path.basename(d)
        session_id = session_id_from_dirname(dirname)
        npz_path = os.path.join(d, "attention_summary.npz")
        if not os.path.exists(npz_path):
            print(f"  [{session_id}] skip: no attention_summary.npz")
            continue

        data = np.load(npz_path)
        token_token_mean = data["token_token_mean"]  # (n_layers, n_heads, n_bins, n_bins), full buffered domain
        bin_centers = data["bin_centers"]

        width = attention_width_windowed_per_query(token_token_mean, bin_centers, window_radius_ms=WINDOW_RADIUS_MS)
        excess = attention_width_windowed_excess(width, bin_centers, window_radius_ms=WINDOW_RADIUS_MS)

        disp = (bin_centers >= DISPLAY_LO_MS) & (bin_centers < DISPLAY_HI_MS)
        bin_centers_disp = bin_centers[disp]
        width_disp = width[:, :, disp]
        excess_disp = excess[:, :, disp]

        dist = np.abs(bin_centers[None, :] - bin_centers[:, None])
        in_window = dist <= WINDOW_RADIUS_MS
        with np.errstate(invalid="ignore"):
            null_full = np.nanmean(np.where(in_window, dist, np.nan), axis=1)
        null_disp = null_full[disp]

        title = f"session {session_id} / HVA / seed0 / buf250\nwindowed (+/-{WINDOW_RADIUS_MS:.0f}ms) attention width"
        plot_curve(
            width_disp, bin_centers_disp, null_disp, title,
            f"windowed attention width (ms)\nmean |lag| within +/-{WINDOW_RADIUS_MS:.0f}ms of query",
            os.path.join(d, "attention_width_windowed_curve.png"),
        )
        plot_curve(
            excess_disp, bin_centers_disp, None,
            f"session {session_id} / HVA / seed0 / buf250\nwindowed (+/-{WINDOW_RADIUS_MS:.0f}ms) attention width excess",
            "windowed excess width (ms)\nreal - windowed uniform null",
            os.path.join(d, "attention_width_windowed_excess_curve.png"),
        )
        np.savez(
            os.path.join(d, "attention_width_windowed_summary.npz"),
            width_windowed=width_disp, excess_windowed=excess_disp,
            null_windowed=null_disp,
            bin_centers_display=bin_centers_disp, window_radius_ms=WINDOW_RADIUS_MS,
        )
        print(f"  [{session_id}] saved windowed width/excess curves -> {d}")


if __name__ == "__main__":
    main()
