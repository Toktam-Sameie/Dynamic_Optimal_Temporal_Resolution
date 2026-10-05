"""
Ranks every (session, layer, head) by how much its attention-width-excess
curve looks like the population U-shape -- see conversation record: "in
order of more correlation with the temporal scale, tell me how you
estimate this correlation."

Method: the reference "U-shape" is the population-mean excess_windowed
curve (mean over ALL heads and ALL sessions, per layer) -- i.e. exactly the
shape shown in cross_session_windowed_excess_by_cluster_seed0_buf250.png,
just not cluster-split. For each individual head, compute the Pearson
correlation between its own excess_windowed(query_time) curve and that
reference curve. High positive r = "this head looks like the U-shape";
near 0 or negative = it doesn't.

ADDITIVE ONLY: reads existing attention_width_windowed_summary.npz files
(scripts/plot_windowed_attention_width.py must already have been run),
writes one new json + csv, touches nothing else.

Output:
  results/attention/head_temporal_scale_ranking.json
  results/attention/head_temporal_scale_ranking.csv

Usage:
    python scripts/rank_heads_by_temporal_scale.py
"""
import glob
import json
import os

import numpy as np
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../src')))
from script_utils import (
    session_id_from_dirname,
    pearson,
)

HERE = os.path.dirname(__file__)
OUT_DIR = os.path.join(HERE, "..", "results", "attention")
PATTERN = os.path.join(OUT_DIR, "*_HVA_seed0_buf250_*", "attention_width_windowed_summary.npz")


def main():
    paths = sorted(
        p for p in glob.glob(PATTERN)
        if "shuffledlabels" not in p and "shuffledspikes" not in p and "multisession" not in p and "randinit" not in p
    )
    sessions = {}
    for p in paths:
        sid = session_id_from_dirname(os.path.basename(os.path.dirname(p)))
        sessions[sid] = np.load(p)
    sids = sorted(sessions.keys())
    print(f"{len(sids)} sessions: {sids}")

    n_layers, n_heads, n_bins = sessions[sids[0]]["excess_windowed"].shape

    # reference U-shape per layer: mean excess curve over ALL heads, ALL sessions
    reference = np.zeros((n_layers, n_bins))
    for layer in range(n_layers):
        all_curves = [sessions[s]["excess_windowed"][layer, h] for s in sids for h in range(n_heads)]
        reference[layer] = np.mean(all_curves, axis=0)

    rows = []
    for s in sids:
        excess = sessions[s]["excess_windowed"]  # (n_layers, n_heads, n_bins)
        for layer in range(n_layers):
            for head in range(n_heads):
                r = pearson(excess[layer, head], reference[layer])
                rows.append({"session": s, "layer": layer, "head": head, "correlation_with_ushape": r})

    rows.sort(key=lambda row: -row["correlation_with_ushape"])

    out_json = os.path.join(OUT_DIR, "head_temporal_scale_ranking.json")
    with open(out_json, "w") as f:
        json.dump({"reference_per_layer": reference.tolist(), "rows": rows}, f, indent=2)
    print(f"saved {out_json}")

    out_csv = os.path.join(OUT_DIR, "head_temporal_scale_ranking.csv")
    with open(out_csv, "w") as f:
        f.write("session,layer,head,correlation_with_ushape\n")
        for row in rows:
            f.write(f"{row['session']},{row['layer']},{row['head']},{row['correlation_with_ushape']:.4f}\n")
    print(f"saved {out_csv}")

    print("\nranked (most U-shape-like first):")
    for row in rows:
        print(f"  session={row['session']} layer={row['layer']} head={row['head']}  r={row['correlation_with_ushape']:.3f}")


if __name__ == "__main__":
    main()
