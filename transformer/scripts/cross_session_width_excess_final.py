"""
The "final" cross-session attention-width-excess plot: combines BOTH fixes
applied so far in the conversation record, which until now had only been
applied one at a time:

  1. Head-index correction (scripts/check_head_alignment.py /
     cross_session_width_excess_aligned.py): raw head index is not a valid
     cross-session grouping key (identity permutation held for only 1/16
     sessions in layer 0, 5/16 in layer 1) -- group by consensus-matched
     cluster instead.
  2. Density correction (scripts/plot_density_corrected_temporal_scale.py):
     divide the key axis by local spike density (PSTH) before computing
     width-excess, so a session's curve isn't partly just tracking firing
     rate.

Previously these were only ever applied separately: the "aligned" plot used
consensus clusters on the RAW curves; the "density-corrected" plot used
naive head-averaging on the CORRECTED curves. This script re-runs the
consensus clustering (scripts/check_head_alignment.py's consensus_align(),
unmodified) directly on the density-corrected excess curves from
results/attention/<ckpt>_<session>/density_corrected_summary.npz, then
aggregates per consensus cluster -- giving the version of the cross-session
plot that both fixes have actually been applied to together.

ADDITIVE ONLY: reads existing density_corrected_summary.npz files (already
saved, no recomputation), writes one new file, touches nothing else.

Output: results/attention/cross_session_width_excess_final_seed0_n16.png

Usage:
    python scripts/cross_session_width_excess_final.py
"""
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(__file__)
sys.path.insert(0, HERE)
from check_head_alignment import session_id_from_dirname, consensus_align  # noqa: E402

OUT_DIR = os.path.join(HERE, "..", "results", "attention")
PATTERN = os.path.join(OUT_DIR, "*_HVA_seed0_*", "density_corrected_summary.npz")


def main():
    paths = sorted(p for p in glob.glob(PATTERN) if "multisession" not in p)
    sessions = [session_id_from_dirname(os.path.basename(os.path.dirname(p))) for p in paths]
    print(f"{len(paths)} sessions with density-corrected summaries: {sessions}")

    curves_by_session = {}
    bin_centers = None
    for p, s in zip(paths, sessions):
        d = np.load(p)
        curves_by_session[s] = np.nan_to_num(d["excess_corr"], nan=0.0)  # (n_layers, n_heads, n_bins)
        if bin_centers is None:
            bin_centers = d["bin_centers"]
    n_layers, n_heads, n_bins = next(iter(curves_by_session.values())).shape

    fig, axes = plt.subplots(n_layers, 1, figsize=(8, 4.2 * n_layers), squeeze=False)
    axes = axes[:, 0]
    for layer, ax in zip(range(n_layers), axes):
        assignments, _, n_iter = consensus_align(curves_by_session, layer, n_heads)
        n_identity = sum(1 for s in sessions if assignments[s] == tuple(range(n_heads)))
        print(f"layer {layer}: consensus (on density-corrected curves) converged in {n_iter} iter(s), "
              f"identity permutation held for {n_identity}/{len(sessions)} sessions")

        clustered = {c: [] for c in range(n_heads)}
        for s in sessions:
            actual = curves_by_session[s][layer]
            for head_i, cluster in enumerate(assignments[s]):
                clustered[cluster].append(actual[head_i])

        for c in range(n_heads):
            arr = np.stack(clustered[c])  # (n_sessions_in_cluster, n_bins)
            mean = arr.mean(axis=0)
            sem = arr.std(axis=0, ddof=1) / np.sqrt(arr.shape[0])
            ax.plot(bin_centers, mean, marker="o", ms=3, label=f"cluster {c} (n={arr.shape[0]} sessions)")
            ax.fill_between(bin_centers, mean - sem, mean + sem, alpha=0.2)
        ax.axhline(0, color="black", ls="--", lw=1, label="uniform-attention null (=0)")
        ax.set_title(f"layer {layer}")
        ax.set_xlabel("query time (ms)")
        ax.set_ylabel("excess width (ms)\ndensity-corrected, real - uniform null")
        ax.legend(fontsize=8)

    fig.suptitle(
        "Cross-session attention-width excess -- FINAL (consensus-aligned heads + density-corrected)\n"
        f"(single-session HVA models, seed=0, n={len(sessions)} sessions; shaded = ±SEM across sessions)"
    )
    fig.tight_layout()
    out_png = os.path.join(OUT_DIR, f"cross_session_width_excess_final_seed0_n{len(sessions)}.png")
    fig.savefig(out_png, dpi=130)
    print(f"saved {out_png}")


if __name__ == "__main__":
    main()
