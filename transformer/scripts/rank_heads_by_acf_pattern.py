"""
Ranks every (session, layer, head) by how much its attention-width-excess
curve looks like the paper's ACF/timescale pattern -- see conversation
record: "extract the curve values from Split_merge_paper_v2.pdf figure 1,
panel f ... and use it for ablation analysis."

Same method as scripts/rank_heads_by_temporal_scale.py, but the reference
curve is no longer the self-referential population-mean U-shape (which
risks circularity -- using attention to validate attention). Instead the
reference is scripts/digitize_paper_fig1f.py's digitized Integration-Split
temporal-scale curve: an independent, non-attention ground-truth pattern
from the paper this whole project is trying to compare against. The SAME
digitized curve is used for both layers (unlike the old script, which fit
a separate reference per layer from the data itself) since it's a single
external reference, not something re-derived per layer.

ADDITIVE ONLY: reads existing attention_width_windowed_summary.npz files
and results/attention/paper_fig1f_digitized.npz (run
scripts/digitize_paper_fig1f.py first if missing), writes one new json +
csv, touches nothing else.

Output:
  results/attention/head_acf_pattern_ranking.json
  results/attention/head_acf_pattern_ranking.csv

Usage:
    python scripts/rank_heads_by_acf_pattern.py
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
ACF_PATH = os.path.join(OUT_DIR, "paper_fig1f_digitized.npz")


def main():
    acf = np.load(ACF_PATH)
    reference = acf["pattern_25bin"]
    bin_centers = acf["bin_centers_ms"]
    print(f"loaded digitized ACF pattern from {ACF_PATH}, {len(reference)} bins")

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
    assert n_bins == len(reference), (
        f"bin-count mismatch: attention curves have {n_bins} bins, "
        f"digitized ACF pattern has {len(reference)} -- re-run digitize_paper_fig1f.py"
    )
    assert np.allclose(sessions[sids[0]]["bin_centers_display"], bin_centers), \
        "bin centers of attention curves and digitized ACF pattern don't match"

    rows = []
    for s in sids:
        excess = sessions[s]["excess_windowed"]  # (n_layers, n_heads, n_bins)
        for layer in range(n_layers):
            for head in range(n_heads):
                r = pearson(excess[layer, head], reference)
                rows.append({"session": s, "layer": layer, "head": head, "correlation_with_acf_pattern": r})

    rows.sort(key=lambda row: -row["correlation_with_acf_pattern"])

    out_json = os.path.join(OUT_DIR, "head_acf_pattern_ranking.json")
    with open(out_json, "w") as f:
        json.dump({"reference_pattern": reference.tolist(), "bin_centers_ms": bin_centers.tolist(), "rows": rows}, f, indent=2)
    print(f"saved {out_json}")

    out_csv = os.path.join(OUT_DIR, "head_acf_pattern_ranking.csv")
    with open(out_csv, "w") as f:
        f.write("session,layer,head,correlation_with_acf_pattern\n")
        for row in rows:
            f.write(f"{row['session']},{row['layer']},{row['head']},{row['correlation_with_acf_pattern']:.4f}\n")
    print(f"saved {out_csv}")

    print("\nranked (most ACF-pattern-like first):")
    for row in rows:
        print(f"  session={row['session']} layer={row['layer']} head={row['head']}  r={row['correlation_with_acf_pattern']:.3f}")


if __name__ == "__main__":
    main()
