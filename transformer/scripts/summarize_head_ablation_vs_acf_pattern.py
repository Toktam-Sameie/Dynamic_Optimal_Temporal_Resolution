"""
Joins scripts/rank_heads_by_acf_pattern.py's per-head correlation against
the paper's digitized ACF/timescale pattern (Fig 1 panel f of
Split_merge_paper_v2.pdf) with scripts/ablate_heads.py's per-head
accuracy-drop results, across all sessions -- see conversation record:
"use it for ablation analysis, for plotting the scatter plot of
correlation versus accuracy drop and also find the monotonic increase (p
values and positive regression slope)."

This mirrors scripts/summarize_head_ablation.py (which used the
self-referential population-mean U-shape as the reference) but swaps in
the independent, non-attention ACF-pattern reference, and adds an explicit
monotonic/linear-trend test on top of the Spearman correlation:
  - Spearman(rho, p): rank-based, tests "more ACF-pattern-like heads tend
    to have larger accuracy drops," without assuming linearity.
  - OLS linregress(slope, p): tests the same relationship as a straight
    line, giving a slope with a sign and its own significance -- a
    positive, significant slope is the "monotonic increase" the
    conversation record asked for, in a form that also reports an
    effect size (ms of accuracy drop per unit of correlation).
Both are reported pooled (all session x layer x head triples) and split
by layer, since layer 0 vs layer 1 have shown very different behavior
throughout this analysis (see
[[transformer-project-attention-analysis-progress]]).

ADDITIVE ONLY: reads existing head_acf_pattern_ranking.json and per-session
*_head_ablation.json files, writes one summary json/csv/png.

Usage:
    python scripts/summarize_head_ablation_vs_acf_pattern.py
"""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr, linregress

HERE = os.path.dirname(__file__)
ATTN_DIR = os.path.join(HERE, "..", "results", "attention")
ABL_DIR = os.path.join(HERE, "..", "results", "ablation")


def trend_stats(x, y):
    rho, p_rho = spearmanr(x, y)
    fit = linregress(x, y)
    return {
        "spearman_rho": float(rho), "spearman_p": float(p_rho),
        "slope": float(fit.slope), "slope_p": float(fit.pvalue),
        "intercept": float(fit.intercept), "r_value": float(fit.rvalue),
        "n": len(x),
    }


def main():
    ranking_path = os.path.join(ATTN_DIR, "head_acf_pattern_ranking.json")
    with open(ranking_path) as f:
        ranking = json.load(f)["rows"]
    corr_lookup = {(r["session"], r["layer"], r["head"]): r["correlation_with_acf_pattern"] for r in ranking}

    ablation_paths = sorted(glob.glob(os.path.join(ABL_DIR, "*_head_ablation.json")))
    print(f"{len(ablation_paths)} session ablation files found")

    joined = []
    for p in ablation_paths:
        with open(p) as f:
            data = json.load(f)
        sid = data["session"]
        for a in data["ablations"]:
            key = (sid, a["layer"], a["head"])
            if key not in corr_lookup:
                print(f"  WARNING: no ACF-pattern correlation found for {key}, skipping")
                continue
            joined.append({
                "session": sid, "layer": a["layer"], "head": a["head"],
                "correlation_with_acf_pattern": corr_lookup[key],
                "baseline_acc": data["baseline_acc"],
                "ablated_acc": a["ablated_acc"],
                "acc_drop": a["acc_drop"],
                "acc_drop_pct_of_baseline": a["acc_drop_pct_of_baseline"],
            })

    if not joined:
        print("nothing to summarize -- run rank_heads_by_acf_pattern.py and ablate_heads.py (all sessions) first")
        return

    corr = np.array([j["correlation_with_acf_pattern"] for j in joined])
    drop = np.array([j["acc_drop"] for j in joined])
    pooled = trend_stats(corr, drop)
    print(f"\nPooled (n={pooled['n']}): Spearman rho={pooled['spearman_rho']:.3f} (p={pooled['spearman_p']:.4g})  "
          f"| OLS slope={pooled['slope']:+.4f} (p={pooled['slope_p']:.4g}), r={pooled['r_value']:.3f}")

    per_layer = {}
    n_layers = max(j["layer"] for j in joined) + 1
    for layer in range(n_layers):
        c = np.array([j["correlation_with_acf_pattern"] for j in joined if j["layer"] == layer])
        d = np.array([j["acc_drop"] for j in joined if j["layer"] == layer])
        if len(c) > 2:
            per_layer[layer] = trend_stats(c, d)
            s = per_layer[layer]
            print(f"  layer {layer} (n={s['n']}): Spearman rho={s['spearman_rho']:.3f} (p={s['spearman_p']:.4g})  "
                  f"| OLS slope={s['slope']:+.4f} (p={s['slope_p']:.4g}), r={s['r_value']:.3f}")

    monotonic_increase = pooled["spearman_rho"] > 0 and pooled["spearman_p"] < 0.05 \
        and pooled["slope"] > 0 and pooled["slope_p"] < 0.05
    print(f"\nMonotonic increase (pooled, rho>0 & slope>0, both p<0.05)? {monotonic_increase}")

    joined_sorted = sorted(joined, key=lambda j: -j["correlation_with_acf_pattern"])
    print("\nranked (most ACF-pattern-like head first) -- correlation vs. accuracy drop when ablated:")
    for j in joined_sorted:
        print(f"  session={j['session']} layer={j['layer']} head={j['head']}  "
              f"r={j['correlation_with_acf_pattern']:+.3f}  acc_drop={j['acc_drop']:+.4f} "
              f"({j['acc_drop_pct_of_baseline']*100:+.1f}% of baseline)")

    out_path = os.path.join(ABL_DIR, "head_ablation_vs_acf_pattern_summary.json")
    with open(out_path, "w") as f:
        json.dump({"pooled": pooled, "per_layer": per_layer,
                    "monotonic_increase": monotonic_increase, "rows": joined_sorted}, f, indent=2)
    print(f"\nsaved {out_path}")

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    colors = plt.cm.tab10.colors
    for layer in range(n_layers):
        c = np.array([j["correlation_with_acf_pattern"] for j in joined if j["layer"] == layer])
        d = np.array([j["acc_drop"] for j in joined if j["layer"] == layer])
        ax.scatter(c, d, color=colors[layer % len(colors)], label=f"layer {layer}", alpha=0.7)

    xs = np.linspace(corr.min(), corr.max(), 50)
    ax.plot(xs, pooled["intercept"] + pooled["slope"] * xs, color="black", lw=1.5, ls="--",
            label=f"OLS fit (slope={pooled['slope']:+.3f}, p={pooled['slope_p']:.2g})")
    ax.axhline(0, color="gray", lw=0.8)
    ax.axvline(0, color="gray", lw=0.8)
    ax.set_xlabel("correlation with paper's digitized ACF pattern (per head)")
    ax.set_ylabel("test-accuracy drop when that head is ablated")
    ax.set_title(
        "Head importance vs. similarity to paper's ACF timescale pattern\n"
        f"Spearman rho={pooled['spearman_rho']:.3f} (p={pooled['spearman_p']:.3g}), "
        f"OLS slope p={pooled['slope_p']:.3g}, n={pooled['n']}"
    )
    ax.legend(fontsize=8)
    fig.tight_layout()
    out_png = os.path.join(ABL_DIR, "head_ablation_vs_acf_pattern_summary.png")
    fig.savefig(out_png, dpi=140, bbox_inches="tight")
    print(f"saved {out_png}")


if __name__ == "__main__":
    main()
