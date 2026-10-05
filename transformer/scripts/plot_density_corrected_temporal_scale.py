"""
Density-corrected temporal-scale metrics (see conversation record's
firing-rate-confound check, scripts/check_firing_rate_confound.py): applies
src/attention.py's density_correct_key_axis() to the full (query_bin,
key_bin) heatmap in each saved attention_summary.npz, then recomputes
attention_width_excess() and mass_window_per_query() on the corrected
heatmap -- giving density-corrected versions of BOTH prior temporal-scale
analyses, directly comparable to their raw (uncorrected) counterparts.

No re-run of inference / no model needed: reuses the already-saved
token_token_mean from attention_summary.npz, and recomputes each session's
PSTH straight from the cached spike data (same helper as
check_firing_rate_confound.py) for the same test split.

ADDITIVE ONLY, same convention as the other analysis scripts: writes NEW
files, does not touch attention_summary.npz, mass_window_summary.npz, or any
existing plot.

Per session: results/attention/<ckpt>_<session>/density_corrected_curve.png
  (raw vs. density-corrected width-excess and mass-window, overlaid, one
  subplot pair per layer) + density_corrected_summary.npz.
Cross-session (head-averaged within layer, mean +/- SEM across the 16
single-session HVA models, same convention as the other cross-session
plots): results/attention/cross_session_density_corrected_seed0_n16.png

Usage:
    python scripts/plot_density_corrected_temporal_scale.py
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
from data import SessionData  # noqa: E402
from splits import stratified_trial_split  # noqa: E402
from attention import (  # noqa: E402
    attention_width_excess, attention_width_per_query,
    mass_window_per_query, density_correct_key_axis,
)

sys.path.insert(0, HERE)
from check_firing_rate_confound import psth_counts  # noqa: E402

CACHE_DIR = os.path.join(HERE, "..", "cache")
OUT_DIR = os.path.join(HERE, "..", "results", "attention")
DEFAULT_PATTERN = os.path.join(OUT_DIR, "*_HVA_seed0_*", "attention_summary.npz")


def session_id_from_dirname(dirname: str) -> str:
    return dirname.split("_HVA_seed0_")[-1]


def process_session(session_id, region, seed, summary_path):
    d = np.load(summary_path)
    token_token_mean = d["token_token_mean"]
    centers = d["bin_centers"]
    edges = np.concatenate([centers - (centers[1] - centers[0]) / 2, [centers[-1] + (centers[1] - centers[0]) / 2]])

    sd = SessionData.load(os.path.join(CACHE_DIR, f"{session_id}_{region}.npz"))
    splits = stratified_trial_split(sd.combined_labels(), seed=seed, val_frac=0.15, test_frac=0.15)
    psth = psth_counts(sd, splits.test, edges)

    corrected = density_correct_key_axis(token_token_mean, psth)

    width_raw = attention_width_per_query(token_token_mean, centers)
    excess_raw = attention_width_excess(width_raw, centers)
    width_corr = attention_width_per_query(np.nan_to_num(corrected, nan=0.0), centers)
    excess_corr = attention_width_excess(width_corr, centers)

    mw_raw = mass_window_per_query(token_token_mean, centers, mass_frac=0.6)["window_ms"]
    mw_corr = mass_window_per_query(np.nan_to_num(corrected, nan=0.0), centers, mass_frac=0.6)["window_ms"]

    return {
        "bin_centers": centers, "psth": psth,
        "excess_raw": excess_raw, "excess_corr": excess_corr,
        "mass_window_raw": mw_raw, "mass_window_corr": mw_corr,
    }


def plot_session(result, title, out_path):
    n_layers = result["excess_raw"].shape[0]
    fig, axes = plt.subplots(n_layers, 2, figsize=(13, 4.2 * n_layers), squeeze=False)
    centers = result["bin_centers"]
    for l in range(n_layers):
        ax = axes[l][0]
        raw_m = result["excess_raw"][l].mean(axis=0)
        corr_m = result["excess_corr"][l].mean(axis=0)
        ax.axhline(0, color="black", ls="--", lw=1)
        ax.plot(centers, raw_m, marker="o", ms=3, color="#b5504a", label="raw (uncorrected)")
        ax.plot(centers, corr_m, marker="o", ms=3, color="#2c7a63", label="density-corrected")
        ax.set_title(f"layer {l}: width-excess, head-avg"); ax.set_xlabel("query time (ms)"); ax.set_ylabel("excess width (ms)")
        ax.legend(fontsize=8)

        ax2 = axes[l][1]
        raw_w = np.nanmean(result["mass_window_raw"][l], axis=0)
        corr_w = np.nanmean(result["mass_window_corr"][l], axis=0)
        ax2.plot(centers, raw_w, marker="o", ms=3, color="#b5504a", label="raw (uncorrected)")
        ax2.plot(centers, corr_w, marker="o", ms=3, color="#2c7a63", label="density-corrected")
        ax2.set_title(f"layer {l}: 60%-mass window (free), head-avg"); ax2.set_xlabel("query time (ms)"); ax2.set_ylabel("window (ms)")
        ax2.legend(fontsize=8)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def main():
    paths = sorted(p for p in glob.glob(DEFAULT_PATTERN) if "multisession" not in p)
    sessions = [session_id_from_dirname(os.path.basename(os.path.dirname(p))) for p in paths]
    print(f"{len(paths)} sessions: {sessions}")

    per_session = {}
    for p, sid in zip(paths, sessions):
        result = process_session(sid, "HVA", 0, p)
        per_session[sid] = result
        session_dir = os.path.dirname(p)
        np.savez(os.path.join(session_dir, "density_corrected_summary.npz"), **result)
        plot_session(result, f"session {sid} / HVA -- raw vs. density-corrected", os.path.join(session_dir, "density_corrected_curve.png"))
        print(f"  [{sid}] saved -> {session_dir}/density_corrected_curve.png")

    centers = per_session[sessions[0]]["bin_centers"]
    n_layers = per_session[sessions[0]]["excess_raw"].shape[0]
    fig, axes = plt.subplots(n_layers, 2, figsize=(13, 4.2 * n_layers), squeeze=False)
    for l in range(n_layers):
        ax = axes[l][0]
        for key, label, color in [("excess_raw", "raw (uncorrected)", "#b5504a"), ("excess_corr", "density-corrected", "#2c7a63")]:
            arr = np.stack([per_session[s][key][l].mean(axis=0) for s in sessions])
            m = arr.mean(axis=0); sem = arr.std(axis=0, ddof=1) / np.sqrt(arr.shape[0])
            ax.plot(centers, m, marker="o", ms=3, color=color, label=label)
            ax.fill_between(centers, m - sem, m + sem, alpha=0.2, color=color)
        ax.axhline(0, color="black", ls="--", lw=1)
        ax.set_title(f"layer {l}: width-excess"); ax.set_xlabel("query time (ms)"); ax.set_ylabel("excess width (ms)")
        ax.legend(fontsize=8)

        ax2 = axes[l][1]
        for key, label, color in [("mass_window_raw", "raw (uncorrected)", "#b5504a"), ("mass_window_corr", "density-corrected", "#2c7a63")]:
            arr = np.stack([np.nanmean(per_session[s][key][l], axis=0) for s in sessions])
            m = np.nanmean(arr, axis=0); sem = np.nanstd(arr, axis=0, ddof=1) / np.sqrt(arr.shape[0])
            ax2.plot(centers, m, marker="o", ms=3, color=color, label=label)
            ax2.fill_between(centers, m - sem, m + sem, alpha=0.2, color=color)
        ax2.set_title(f"layer {l}: 60%-mass window (free)"); ax2.set_xlabel("query time (ms)"); ax2.set_ylabel("window (ms)")
        ax2.legend(fontsize=8)
    fig.suptitle(f"Raw vs. density-corrected temporal-scale metrics, n={len(sessions)} sessions, seed=0, head-averaged; shaded=+/-SEM")
    fig.tight_layout()
    out_png = os.path.join(OUT_DIR, f"cross_session_density_corrected_seed0_n{len(sessions)}.png")
    fig.savefig(out_png, dpi=130)
    print(f"saved {out_png}")


if __name__ == "__main__":
    main()
