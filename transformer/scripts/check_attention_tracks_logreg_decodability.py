"""
Stronger, NON-CIRCULAR follow-up to check_attention_tracks_information_peak.py.

That script located the "informative peak" using attention's OWN marginal
(averaged over query rows) -- defensible, but not fully independent, since
it explains attention width using another quantity built from attention
itself. This script instead uses scripts/logreg_windowed_temporal_scale.py's
acc_per_query -- a genuinely external, non-attention measure of how
decodable the stimulus is from a LOCAL window centered at each query time
(a fresh logistic regression fit per window) -- as the "where is the
information" signal, and asks whether attention's excess width at each
query time tracks it: high local decodability -> attention should be
narrower (closer to "home"); low local decodability -> wider (has to
reach further for signal). This is the literal, external version of the
PI's critique, immune to the "used attention to explain attention" concern.

Method: for each of the 9 sessions with both a real buf250 attention
checkpoint and a logreg_windowed run, take acc_per_query's 10 query points
(0,25,...,225ms, +/-125ms windows each) as-is (no interpolation), find the
NEAREST attention bin_centers entry to each of those 10 points, and read off
attention_width_excess there, per (layer, head). Pool across sessions/heads
and correlate excess_width against acc_per_query (expect NEGATIVE
correlation if the PI's story holds: more locally decodable => narrower).

ADDITIVE ONLY: reads existing attention_summary.npz + *_logreg_windowed.npz,
writes one new json + one plot.

Output:
  results/attention/informative_peak_check_logreg.json
  results/attention/informative_peak_check_logreg.png

Usage:
    python scripts/check_attention_tracks_logreg_decodability.py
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
ATTN_DIR = os.path.join(HERE, "..", "results", "attention")
LOGREG_DIR = os.path.join(HERE, "..", "results", "logreg_windowed")


def session_id_from_attn_dirname(dirname):
    return dirname.split("_HVA_")[0]


def attn_path_for_session(sid):
    matches = [
        p for p in glob.glob(os.path.join(ATTN_DIR, f"{sid}_HVA_seed0_buf250_*", "attention_summary.npz"))
        if "shuffledlabels" not in p and "shuffledspikes" not in p and "multisession" not in p
    ]
    return matches[0] if matches else None


def main():
    logreg_paths = sorted(glob.glob(os.path.join(LOGREG_DIR, "*_HVA_logreg_windowed.npz")))
    sessions = [os.path.basename(p).split("_HVA_")[0] for p in logreg_paths]
    print(f"found {len(sessions)} sessions with logreg_windowed results: {sessions}")

    rows = []
    pooled_acc, pooled_excess, pooled_layer = [], [], []

    for sid, lpath in zip(sessions, logreg_paths):
        apath = attn_path_for_session(sid)
        if apath is None:
            print(f"  skip {sid}: no real buf250 attention_summary.npz")
            continue
        lg = np.load(lpath)
        at = np.load(apath)

        query_times = lg["query_times"]  # (10,), ms -- 0,25,...,225
        acc = lg["acc_per_query"]  # (10,)
        bin_centers = at["bin_centers"]  # (75,), ms
        excess = at["attention_width_excess"]  # (n_layers, n_heads, 75)
        n_layers, n_heads = excess.shape[0], excess.shape[1]

        # nearest attention bin for each logreg query time
        nearest_idx = np.array([np.argmin(np.abs(bin_centers - qt)) for qt in query_times])

        for l in range(n_layers):
            for h in range(n_heads):
                excess_at_qt = excess[l, h][nearest_idx]  # (10,)
                r, p = pearsonr(acc, excess_at_qt)
                rows.append(dict(session=sid, layer=int(l), head=int(h), r=float(r), p=float(p), n=len(acc)))
                pooled_acc.append(acc)
                pooled_excess.append(excess_at_qt)
                pooled_layer.append(l)

    r_all = np.array([row["r"] for row in rows])
    summary = dict(
        n_rows=len(rows),
        mean_r=float(np.mean(r_all)),
        median_r=float(np.median(r_all)),
        frac_negative=float(np.mean(r_all < 0)),
        per_layer={},
    )
    for l in sorted(set(row["layer"] for row in rows)):
        mask = np.array([row["layer"] == l for row in rows])
        summary["per_layer"][str(l)] = dict(n=int(mask.sum()), mean_r=float(r_all[mask].mean()))

    pooled_acc_arr = np.concatenate(pooled_acc)
    pooled_excess_arr = np.concatenate(pooled_excess)
    r_pool, p_pool = pearsonr(pooled_acc_arr, pooled_excess_arr)
    summary["pooled_r"] = float(r_pool)
    summary["pooled_p"] = float(p_pool)
    summary["pooled_n"] = int(len(pooled_acc_arr))

    out_json = os.path.join(ATTN_DIR, "informative_peak_check_logreg.json")
    with open(out_json, "w") as f:
        json.dump(dict(summary=summary, rows=rows), f, indent=2)
    print(f"saved -> {out_json}")
    print(json.dumps(summary, indent=2))

    fig, ax = plt.subplots(figsize=(6, 5))
    pooled_layer_arr = np.repeat(pooled_layer, [len(x) for x in pooled_acc])
    for l, color in zip(sorted(set(pooled_layer)), ["tab:blue", "tab:orange"]):
        m = pooled_layer_arr == l
        ax.scatter(pooled_acc_arr[m], pooled_excess_arr[m], s=10, alpha=0.35, color=color, label=f"layer {l}")
    fit = np.polyfit(pooled_acc_arr, pooled_excess_arr, 1)
    xs = np.array([pooled_acc_arr.min(), pooled_acc_arr.max()])
    ax.plot(xs, np.polyval(fit, xs), "k--", linewidth=1.3)
    ax.set_xlabel("local decodability at this query time\n(windowed logreg accuracy, independent of attention)")
    ax.set_ylabel("attention excess width (ms)\nat the nearest matching query time")
    ax.set_title(f"pooled: r={r_pool:.2f}, p={p_pool:.1e}, n={len(pooled_acc_arr)}\n"
                 f"(negative r = more decodable moments get narrower attention, as predicted)")
    ax.legend()
    fig.tight_layout()
    out_png = os.path.join(ATTN_DIR, "informative_peak_check_logreg.png")
    fig.savefig(out_png, dpi=130)
    print(f"saved -> {out_png}")


if __name__ == "__main__":
    main()
