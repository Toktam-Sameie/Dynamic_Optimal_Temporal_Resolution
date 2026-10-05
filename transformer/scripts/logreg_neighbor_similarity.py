"""
Neighbor-similarity proxy for "optimal temporal resolution" from a SINGLE
fine-grained logistic-regression fit, without running the full Split-Merge
combinatorial bin search (~/my_project/Split_Merge/Split_Merge_Just_Logistic_Regression.py)
-- see conversation record.

Idea: Split-Merge finds optimal bin edges by explicitly testing whether
merging two adjacent time bins helps or hurts held-out decode error. A
single fitted model can't run that search, but if two adjacent fine
time-bins have nearly IDENTICAL fitted weight, the model already isn't
distinguishing them -- exactly the condition under which Split-Merge would
merge them. So: "roughness" = how much the fitted |coefficient| changes
between neighboring fine bins, computed from
scripts/logreg_windowed_temporal_scale.py's already-saved
importance(query_time, lag) arrays (no new model fitting needed).

  roughness(query_t) = mean_k |importance[query_t, k+1] - importance[query_t, k]|
                        / mean_k importance[query_t, k]     (scale-invariant)

LOW roughness -> neighboring bins are interchangeable -> Split-Merge-style
optimal bins there would be WIDE/coarse (same direction as a wide attention
width). HIGH roughness -> neighbors differ sharply -> optimal bins would
stay NARROW/fine (same direction as a narrow attention width). So this
curve's shape should be compared to the attention-width curves with that
correspondence in mind, not by literal sign -- e.g. if attention width is
high (wide) early/late and low (narrow) mid-trial, the U-shape hypothesis
predicts roughness should be roughly the MIRROR of that (low early/late,
high mid-trial), not the same shape.

This is a proxy, not the literal Split-Merge answer (see conversation
record: the rigorous single-fit version would use a fused-lasso/temporal-
smoothness penalty instead of ordinary L2, which directly solves a convex
relaxation of the same merge decision -- worth doing later if this proxy
looks informative).

ADDITIVE ONLY: reads existing *_logreg_windowed.npz files
(scripts/logreg_windowed_temporal_scale.py must already have been run),
writes one new png + npz.

Usage:
    python scripts/logreg_neighbor_similarity.py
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

    roughness = np.zeros((len(sessions), len(query_times)))
    for si, d in enumerate(data):
        importance = d["importance"]  # (n_query, n_lag_bins)
        for qi in range(importance.shape[0]):
            w = importance[qi]
            diffs = np.abs(np.diff(w))
            mean_w = w.mean()
            roughness[si, qi] = diffs.mean() / mean_w if mean_w > 0 else np.nan

    roughness_mean = np.nanmean(roughness, axis=0)
    roughness_sem = np.nanstd(roughness, axis=0, ddof=1) / np.sqrt(roughness.shape[0])

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(query_times, roughness_mean, marker="o", color="tab:brown")
    ax.fill_between(query_times, roughness_mean - roughness_sem, roughness_mean + roughness_sem, alpha=0.25, color="tab:brown")
    ax.set_xlabel("query time (ms)")
    ax.set_ylabel("neighbor roughness\n(scale-invariant |Δcoefficient| between adjacent bins)")
    ax.set_title(
        f"Logistic-regression neighbor-similarity proxy for optimal temporal resolution\n"
        f"(n={len(sessions)} sessions, shaded=SEM). LOW = neighbors interchangeable -> "
        f"Split-Merge-style bins would be WIDE there.\nHIGH = neighbors differ -> bins would stay NARROW. "
        f"Compare shape to attention width curves MIRRORED (see conversation record)."
    )
    fig.tight_layout()
    out_png = os.path.join(OUT_DIR, "logreg_neighbor_roughness.png")
    fig.savefig(out_png, dpi=140, bbox_inches="tight")
    print(f"saved {out_png}")

    np.savez(
        os.path.join(OUT_DIR, "logreg_neighbor_roughness.npz"),
        sessions=np.array(sessions), query_times=query_times,
        roughness=roughness, roughness_mean=roughness_mean, roughness_sem=roughness_sem,
    )
    print(f"saved {os.path.join(OUT_DIR, 'logreg_neighbor_roughness.npz')}")


if __name__ == "__main__":
    main()
