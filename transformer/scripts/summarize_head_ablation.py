"""
Joins scripts/rank_heads_by_temporal_scale.py's per-head U-shape
correlation with scripts/ablate_heads.py's per-head accuracy-drop results,
across all sessions -- the actual test from conversation record: "hopefully
see the one with attention head explain[ing] more of accuracy [drop]", i.e.
does correlation-with-U-shape predict how much a head matters for accuracy.

Headline number: Spearman correlation between correlation_with_ushape and
acc_drop, pooled over every (session, layer, head) -- positive and
significant would support "more U-shape-like heads matter more for
accuracy"; near zero would not.

ADDITIVE ONLY: reads existing head_temporal_scale_ranking.json and
per-session *_head_ablation.json files, writes one summary json/csv/png.

Usage:
    python scripts/summarize_head_ablation.py
"""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

HERE = os.path.dirname(__file__)
ATTN_DIR = os.path.join(HERE, "..", "results", "attention")
ABL_DIR = os.path.join(HERE, "..", "results", "ablation")


def main():
    ranking_path = os.path.join(ATTN_DIR, "head_temporal_scale_ranking.json")
    with open(ranking_path) as f:
        ranking = json.load(f)["rows"]
    corr_lookup = {(r["session"], r["layer"], r["head"]): r["correlation_with_ushape"] for r in ranking}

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
                print(f"  WARNING: no U-shape correlation found for {key}, skipping")
                continue
            joined.append({
                "session": sid, "layer": a["layer"], "head": a["head"],
                "correlation_with_ushape": corr_lookup[key],
                "baseline_acc": data["baseline_acc"],
                "ablated_acc": a["ablated_acc"],
                "acc_drop": a["acc_drop"],
                "acc_drop_pct_of_baseline": a["acc_drop_pct_of_baseline"],
            })

    if not joined:
        print("nothing to summarize -- run rank_heads_by_temporal_scale.py and ablate_heads.py (all sessions) first")
        return

    corr = np.array([j["correlation_with_ushape"] for j in joined])
    drop = np.array([j["acc_drop"] for j in joined])
    rho, pval = spearmanr(corr, drop)
    print(f"\nSpearman(correlation_with_ushape, acc_drop), n={len(joined)}: rho={rho:.3f}, p={pval:.4g}")

    # also per-layer, since layer 0 vs layer 1 may behave very differently
    # (see transformer-project-attention-analysis-progress: layer 1's excess
    # is much weaker/noisier than layer 0's)
    per_layer = {}
    n_layers = max(j["layer"] for j in joined) + 1
    for layer in range(n_layers):
        c = np.array([j["correlation_with_ushape"] for j in joined if j["layer"] == layer])
        d = np.array([j["acc_drop"] for j in joined if j["layer"] == layer])
        if len(c) > 2:
            r, p = spearmanr(c, d)
            per_layer[layer] = {"rho": float(r), "p": float(p), "n": len(c)}
            print(f"  layer {layer}: rho={r:.3f}, p={p:.4g}, n={len(c)}")

    joined_sorted = sorted(joined, key=lambda j: -j["correlation_with_ushape"])
    print("\nranked (most U-shape-like head first) -- correlation vs. accuracy drop when ablated:")
    for j in joined_sorted:
        print(f"  session={j['session']} layer={j['layer']} head={j['head']}  "
              f"r={j['correlation_with_ushape']:+.3f}  acc_drop={j['acc_drop']:+.4f} "
              f"({j['acc_drop_pct_of_baseline']*100:+.1f}% of baseline)")

    out_path = os.path.join(ABL_DIR, "head_ablation_vs_ushape_summary.json")
    with open(out_path, "w") as f:
        json.dump({"spearman_rho": float(rho), "spearman_p": float(pval), "per_layer": per_layer, "rows": joined_sorted}, f, indent=2)
    print(f"\nsaved {out_path}")

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    colors = plt.cm.tab10.colors
    for layer in range(n_layers):
        c = [j["correlation_with_ushape"] for j in joined if j["layer"] == layer]
        d = [j["acc_drop"] for j in joined if j["layer"] == layer]
        ax.scatter(c, d, color=colors[layer % len(colors)], label=f"layer {layer}", alpha=0.7)
    ax.axhline(0, color="gray", lw=0.8)
    ax.axvline(0, color="gray", lw=0.8)
    ax.set_xlabel("correlation with population U-shape (per head)")
    ax.set_ylabel("test-accuracy drop when that head is ablated")
    ax.set_title(f"Head importance vs. temporal-scale similarity\nSpearman rho={rho:.3f} (p={pval:.3g}), n={len(joined)} (session x layer x head)")
    ax.legend()
    fig.tight_layout()
    out_png = os.path.join(ABL_DIR, "head_ablation_vs_ushape_summary.png")
    fig.savefig(out_png, dpi=140, bbox_inches="tight")
    print(f"saved {out_png}")


if __name__ == "__main__":
    main()
