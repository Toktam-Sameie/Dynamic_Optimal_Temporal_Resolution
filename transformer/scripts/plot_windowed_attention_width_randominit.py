"""
Random-init control version of scripts/plot_windowed_attention_width.py --
identical in every way except it reads *_HVA_randinit0_buf250_* dirs
(untrained model, see scripts/make_random_init_checkpoints.py) instead of
*_HVA_seed0_buf250_* (trained). See conversation record: this is step 2 of
3 in the random-init control pipeline (make checkpoints -> this -> cluster
aggregate).

ADDITIVE ONLY, same as the original: reads existing attention_summary.npz
files (already saved by scripts/plot_attention.py run against the
random-init checkpoints), writes new plots + a windowed-summary npz per
session dir. Never touches the real (*_seed0_*) dirs or files.

Usage:
    python scripts/plot_windowed_attention_width_randominit.py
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
    """Every results/attention/<...>_HVA_randinit0_buf250_<...> dir -- the
    random-init counterpart to the real session_dirs() filter. This glob
    pattern cannot collide with the real *_HVA_seed0_buf250_* one by
    construction (see make_random_init_checkpoints.py's docstring)."""
    pattern = os.path.join(OUT_DIR, "*_HVA_randinit0_buf250_*")
    return sorted(glob.glob(pattern))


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
    print(f"{len(dirs)} random-init buf250 sessions found: {[session_id_from_dirname(os.path.basename(d)) for d in dirs]}")

    for d in dirs:
        dirname = os.path.basename(d)
        session_id = session_id_from_dirname(dirname)
        npz_path = os.path.join(d, "attention_summary.npz")
        if not os.path.exists(npz_path):
            print(f"  [{session_id}] skip: no attention_summary.npz")
            continue

        data = np.load(npz_path)
        token_token_mean = data["token_token_mean"]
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

        title = f"session {session_id} / HVA / RANDOM-INIT (untrained) / buf250\nwindowed (+/-{WINDOW_RADIUS_MS:.0f}ms) attention width"
        plot_curve(
            width_disp, bin_centers_disp, null_disp, title,
            f"windowed attention width (ms)\nmean |lag| within +/-{WINDOW_RADIUS_MS:.0f}ms of query",
            os.path.join(d, "attention_width_windowed_curve.png"),
        )
        plot_curve(
            excess_disp, bin_centers_disp, None,
            f"session {session_id} / HVA / RANDOM-INIT (untrained) / buf250\nwindowed (+/-{WINDOW_RADIUS_MS:.0f}ms) attention width excess",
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
