"""
Small variant on the coverage-window temporal-scale idea, per conversation
record: (1) force the window to be CENTERED on the query (key-query,
symmetric in |lag|) rather than the free/off-center reading used in
scripts/plot_temporal_scale_window.py, and (2) sweep the mass fraction
across several values (default 20/40/60/80%) instead of a single 60%,
to see how the window scales with how much of the distribution you demand.

Reuses src/attention.py's mass_window_symmetric_per_query() (already built
for scripts/plot_temporal_scale_window.py) and adds
mass_window_symmetric_uniform_null() -- the geometric null needed because
the centered reading is heavily inflated by trial-boundary geometry near
the edges (confirmed in the earlier n_bins-based sweep: ~280ms near t=0/250
vs ~110-150ms mid-trial, purely from being forced to reach symmetrically
into a side of the trial that barely exists yet). Two figures are produced
per run so the raw and null-corrected views are both available:

  - cross_session_mass_window_centered_sweep_seed0_n16.png: raw centered
    window (mean +/- SEM across the 16 sessions, head-averaged within
    layer) with the geometric null overlaid, one row per mass_frac, one
    column per layer.
  - cross_session_mass_window_centered_excess_seed0_n16.png: same grid,
    but raw - null ("excess" over the geometric floor) per session before
    aggregating -- this is the version to actually interpret; a flat line
    at 0 means "no more structure than trial-boundary geometry alone would
    produce" at that query time and mass_frac.

ADDITIVE ONLY: reads existing attention_summary.npz files, no re-run of
inference, writes two new files, touches nothing from prior analyses.

Usage:
    python scripts/plot_mass_window_centered_sweep.py
    python scripts/plot_mass_window_centered_sweep.py --mass-fracs 0.2,0.4,0.6,0.8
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
from attention import mass_window_symmetric_per_query, mass_window_symmetric_uniform_null  # noqa: E402

OUT_DIR = os.path.join(HERE, "..", "results", "attention")
PATTERN = os.path.join(OUT_DIR, "*_HVA_seed0_*", "attention_summary.npz")


def session_id_from_dirname(dirname: str) -> str:
    return dirname.split("_HVA_seed0_")[-1]


def main(args):
    paths = sorted(p for p in glob.glob(PATTERN) if "multisession" not in p)
    sessions = [session_id_from_dirname(os.path.basename(os.path.dirname(p))) for p in paths]
    mass_fracs = [float(x) for x in args.mass_fracs.split(",")]
    print(f"{len(paths)} sessions, mass_fracs={mass_fracs}")

    centers = None
    raw_by_frac = {f: {} for f in mass_fracs}  # frac -> session -> (n_layers, n_heads, n_bins)
    for p, sid in zip(paths, sessions):
        d = np.load(p)
        centers = d["bin_centers"]
        for f in mass_fracs:
            raw_by_frac[f][sid] = mass_window_symmetric_per_query(d["token_token_mean"], centers, mass_frac=f)["window_ms"]

    n_layers = raw_by_frac[mass_fracs[0]][sessions[0]].shape[0]
    null_by_frac = {f: mass_window_symmetric_uniform_null(centers, f) for f in mass_fracs}

    def make_grid(excess: bool):
        fig, axes = plt.subplots(len(mass_fracs), n_layers, figsize=(6.5 * n_layers, 3.4 * len(mass_fracs)), squeeze=False)
        for i, f in enumerate(mass_fracs):
            null = null_by_frac[f]
            for l in range(n_layers):
                ax = axes[i][l]
                per_session = np.stack([raw_by_frac[f][s][l].mean(axis=0) for s in sessions])  # (n_sessions, n_bins), head-avg
                if excess:
                    per_session = per_session - null[None, :]
                m = per_session.mean(axis=0)
                sem = per_session.std(axis=0, ddof=1) / np.sqrt(per_session.shape[0])
                ax.plot(centers, m, marker="o", ms=2.5, color="#35618f", label="attention (mean±SEM, 16 sessions)")
                ax.fill_between(centers, m - sem, m + sem, alpha=0.2, color="#35618f")
                if excess:
                    ax.axhline(0, color="black", ls="--", lw=1, label="geometric null (=0)")
                else:
                    ax.plot(centers, null, color="black", ls="--", lw=1.3, label="uniform-attention geometric null")
                if i == 0:
                    ax.set_title(f"layer {l}")
                if l == 0:
                    ax.set_ylabel(f"{int(f*100)}%-mass\nwindow (ms)")
                if i == len(mass_fracs) - 1:
                    ax.set_xlabel("query time (ms)")
                if i == 0 and l == 0:
                    ax.legend(fontsize=7)
        return fig

    fig_raw = make_grid(excess=False)
    fig_raw.suptitle(
        f"Centered (query-symmetric) {'/'.join(str(int(f*100))+'%' for f in mass_fracs)}-mass window vs. geometric null\n"
        f"(single-session HVA models, seed=0, n={len(sessions)} sessions, head-averaged)"
    )
    fig_raw.tight_layout()
    out_raw = os.path.join(OUT_DIR, f"cross_session_mass_window_centered_sweep_seed0_n{len(sessions)}.png")
    fig_raw.savefig(out_raw, dpi=130)
    print(f"saved {out_raw}")

    fig_exc = make_grid(excess=True)
    fig_exc.suptitle(
        f"Centered (query-symmetric) mass-window EXCESS over geometric null\n"
        f"(single-session HVA models, seed=0, n={len(sessions)} sessions, head-averaged; shaded=+/-SEM)"
    )
    fig_exc.tight_layout()
    out_exc = os.path.join(OUT_DIR, f"cross_session_mass_window_centered_excess_seed0_n{len(sessions)}.png")
    fig_exc.savefig(out_exc, dpi=130)
    print(f"saved {out_exc}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mass-fracs", default="0.2,0.4,0.6,0.8")
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
