"""
Direct test of the PI's critique (see conversation record: the attention
heatmaps' vertical stripes, and the attention-width U-shape built from them,
might just be showing WHERE the stimulus information is decodable, not a
genuine per-query temporal integration/memory scale -- "if it has low
attention width, it means it's close to the peak of information; if high
width, far from the peak of information").

The prediction this makes is precise: attention_width_per_query() (see
src/attention.py) is, by construction, the attention-weighted mean
|key_time - query_time| using only that query's own row. If attention truly
is a vertical stripe -- every query's row puts its mass on the same fixed
key time t* regardless of the query's own time, which is exactly what the
raw token_token_mean heatmaps already showed (see
[[transformer-project-attention-analysis-progress]]) -- then that formula
collapses to just |t* - query_time|: pure distance-to-the-informative-peak,
not a query-local window size at all.

This script builds that distance-to-peak prediction directly from each
(session, layer, head)'s own token_token_mean (no new inference, no
retraining) and checks how well it explains the ACTUAL saved width/excess
curves:

  1. marginal_key_profile(k) = token_token_mean[l, h].mean(axis=0) -- total
     attention key bin k receives, averaged over every query row. t* = the
     key time where that profile peaks.
  2. predicted_width(q) = |bin_centers - t*|; predicted_excess(q) =
     predicted_width(q) - uniform_null(q), using the exact same geometric
     null attention_width_excess() subtracts, so predicted and actual excess
     are on the same footing.
  3. Compare against the REAL saved attention_width_per_query /
     attention_width_excess, restricted to the current-trial display window
     [0, 250)ms (same convention as every other cross-session script here) --
     Pearson r between predicted and actual curves, per (session, layer,
     head), plus a literal location check: does t* fall near where the
     actual excess curve is at its minimum (its "closest to home" point)?

High r / small location offset = the width curve is basically explained by
distance-to-peak alone (confirms the PI's reading). Low r / large offset =
there is real width structure left over that distance-to-peak doesn't
explain.

ADDITIVE ONLY: reads existing attention_summary.npz (real, buf250, seed0
sessions) + the existing consensus-cluster assignment npz from
cross_session_windowed_width_by_cluster.py (for head-cluster labels only,
purely descriptive here), writes one new json + one plot.

Output:
  results/attention/informative_peak_check.json
  results/attention/informative_peak_check.png

Usage:
    python scripts/check_attention_tracks_information_peak.py
"""
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "src"))

OUT_DIR = os.path.join(HERE, "..", "results", "attention")
DISPLAY_LO_MS, DISPLAY_HI_MS = 0.0, 250.0


def real_buf250_paths():
    pattern = os.path.join(OUT_DIR, "*_HVA_seed0_buf250_*", "attention_summary.npz")
    paths = sorted(glob.glob(pattern))
    return [
        p for p in paths
        if "shuffledlabels" not in p and "shuffledspikes" not in p and "multisession" not in p
    ]


def session_id_from_path(path):
    dirname = os.path.basename(os.path.dirname(path))
    return dirname.split("_HVA_")[0]


def load_cluster_assignments():
    """Purely descriptive: attaches each (session, layer, head) to the
    consensus cluster label already computed in
    cross_session_windowed_width_by_cluster.py, so the output json/plot can
    be cross-referenced against that analysis. Returns {} (cluster=-1 for
    everything) if that file is missing rather than failing."""
    path = os.path.join(OUT_DIR, "cross_session_windowed_width_by_cluster_seed0_buf250.npz")
    if not os.path.exists(path):
        return {}
    d = np.load(path, allow_pickle=True)
    sessions = d["sessions"]
    out = {}
    for i, sid in enumerate(sessions):
        out[str(sid)] = {0: d["layer0_assignments"][i], 1: d["layer1_assignments"][i]}
    return out


def main():
    paths = real_buf250_paths()
    print(f"found {len(paths)} real buf250 sessions")
    cluster_assignments = load_cluster_assignments()

    rows = []
    example_curves = []  # a few (session, layer, head) curves to plot literally
    pooled_pred_excess, pooled_actual_excess, pooled_layer = [], [], []

    for path in paths:
        sid = session_id_from_path(path)
        d = np.load(path)
        bin_centers = d["bin_centers"]  # (75,), ms
        ttm = d["token_token_mean"]  # (n_layers, n_heads, 75, 75)
        width = d["attention_width_per_query"]  # (n_layers, n_heads, 75)
        excess = d["attention_width_excess"]  # (n_layers, n_heads, 75)
        n_layers, n_heads = width.shape[0], width.shape[1]

        display_mask = (bin_centers >= DISPLAY_LO_MS) & (bin_centers < DISPLAY_HI_MS)
        dist_full = np.abs(bin_centers[None, :] - bin_centers[:, None])  # (q, k)
        uniform_null = dist_full.mean(axis=1)  # (75,) -- same definition as attention_width_excess()

        for l in range(n_layers):
            for h in range(n_heads):
                marginal = ttm[l, h].mean(axis=0)  # (75,) -- avg over every query row
                t_star = float(bin_centers[np.argmax(marginal)])

                predicted_width = np.abs(bin_centers - t_star)
                predicted_excess = predicted_width - uniform_null

                actual_w = width[l, h][display_mask]
                actual_e = excess[l, h][display_mask]
                pred_w = predicted_width[display_mask]
                pred_e = predicted_excess[display_mask]
                disp_bins = bin_centers[display_mask]

                r_width, p_width = pearsonr(pred_w, actual_w)
                r_excess, p_excess = pearsonr(pred_e, actual_e)

                actual_min_q = float(disp_bins[np.argmin(actual_e)])
                location_offset_ms = abs(t_star - actual_min_q)

                cluster = -1
                if sid in cluster_assignments:
                    cluster = int(cluster_assignments[sid][l][h])

                rows.append(dict(
                    session=sid, layer=int(l), head=int(h), cluster=cluster,
                    t_star=t_star, actual_width_min_query=actual_min_q,
                    location_offset_ms=location_offset_ms,
                    r_width=float(r_width), p_width=float(p_width),
                    r_excess=float(r_excess), p_excess=float(p_excess),
                ))

                pooled_pred_excess.append(pred_e)
                pooled_actual_excess.append(actual_e)
                pooled_layer.append(l)

        # stash one example per session (layer 0, head 0) for the curve-overlay panel
        example_curves.append(dict(
            session=sid, layer=0,
            bin_centers=bin_centers[display_mask].tolist(),
            actual=excess[0, 0][display_mask].tolist(),
            predicted=(np.abs(bin_centers - bin_centers[np.argmax(ttm[0, 0].mean(axis=0))]) - uniform_null)[display_mask].tolist(),
        ))

    r_width_all = np.array([r["r_width"] for r in rows])
    r_excess_all = np.array([r["r_excess"] for r in rows])
    offsets_all = np.array([r["location_offset_ms"] for r in rows])

    summary = dict(
        n_rows=len(rows),
        mean_r_width=float(np.mean(r_width_all)),
        median_r_width=float(np.median(r_width_all)),
        mean_r_excess=float(np.mean(r_excess_all)),
        median_r_excess=float(np.median(r_excess_all)),
        mean_location_offset_ms=float(np.mean(offsets_all)),
        median_location_offset_ms=float(np.median(offsets_all)),
        frac_r_excess_above_0p7=float(np.mean(r_excess_all > 0.7)),
        per_layer={},
    )
    for l in sorted(set(r["layer"] for r in rows)):
        mask = np.array([r["layer"] == l for r in rows])
        summary["per_layer"][str(l)] = dict(
            n=int(mask.sum()),
            mean_r_width=float(r_width_all[mask].mean()),
            mean_r_excess=float(r_excess_all[mask].mean()),
            mean_location_offset_ms=float(offsets_all[mask].mean()),
        )

    out_json = os.path.join(OUT_DIR, "informative_peak_check.json")
    with open(out_json, "w") as f:
        json.dump(dict(summary=summary, rows=rows), f, indent=2)
    print(f"saved -> {out_json}")
    print(json.dumps(summary, indent=2))

    # --- plot: pooled scatter + a few example curve overlays ---
    fig = plt.figure(figsize=(12, 5))
    ax_scatter = fig.add_subplot(1, 2, 1)
    pooled_pred = np.concatenate(pooled_pred_excess)
    pooled_actual = np.concatenate(pooled_actual_excess)
    pooled_layer_arr = np.repeat(pooled_layer, [len(x) for x in pooled_pred_excess])
    for l, color in zip(sorted(set(pooled_layer)), ["tab:blue", "tab:orange"]):
        m = pooled_layer_arr == l
        ax_scatter.scatter(pooled_pred[m], pooled_actual[m], s=6, alpha=0.25, color=color, label=f"layer {l}")
    r_pool, p_pool = pearsonr(pooled_pred, pooled_actual)
    lo, hi = pooled_pred.min(), pooled_pred.max()
    fit = np.polyfit(pooled_pred, pooled_actual, 1)
    ax_scatter.plot([lo, hi], np.polyval(fit, [lo, hi]), "k--", linewidth=1.3)
    ax_scatter.set_xlabel("predicted excess width (pure distance-to-peak), ms")
    ax_scatter.set_ylabel("actual excess width (real attention), ms")
    ax_scatter.set_title(f"pooled across all (session,layer,head,query_time)\nr={r_pool:.2f}, p={p_pool:.1e}, n={len(pooled_pred)}")
    ax_scatter.legend()

    ax_curves = fig.add_subplot(1, 2, 2)
    for ex in example_curves[:9]:
        ax_curves.plot(ex["bin_centers"], ex["actual"], color="tab:blue", alpha=0.5, linewidth=1)
        ax_curves.plot(ex["bin_centers"], ex["predicted"], color="tab:red", alpha=0.5, linewidth=1, linestyle="--")
    ax_curves.plot([], [], color="tab:blue", label="actual excess (layer0 head0)")
    ax_curves.plot([], [], color="tab:red", linestyle="--", label="predicted (distance-to-peak)")
    ax_curves.set_xlabel("query time (ms)")
    ax_curves.set_ylabel("excess width (ms)")
    ax_curves.set_title("layer0/head0, one line per session:\nactual vs. distance-to-peak prediction")
    ax_curves.legend()

    fig.suptitle("Does attention width just track distance to the informative time window?")
    fig.tight_layout()
    out_png = os.path.join(OUT_DIR, "informative_peak_check.png")
    fig.savefig(out_png, dpi=130)
    print(f"saved -> {out_png}")


if __name__ == "__main__":
    main()
