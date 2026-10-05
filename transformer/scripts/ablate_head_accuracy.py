"""
Head-ablation accuracy analysis: for each session, identify the head whose
windowed excess-width curve is MOST similar to the typical (grand-mean)
shape across all consensus clusters (see
scripts/cross_session_windowed_width_by_cluster.py) and the head LEAST
similar to it, per layer. Ablate each (replace its attention weights with
uniform attention over non-padded keys via src/ablation.py -- keeps the
head's value-content contribution, removes only its learned temporal
weighting) and measure the test-accuracy drop vs. a clean forward pass.
Also ablates one control head (whichever cluster ranks in the middle) as a
baseline for "does ablating ANY head hurt, regardless of its shape."

"Most typical" is a proxy for "most U-shaped": with only 9 sessions x 4
heads, there's no independent ground-truth U-shape template, so each
cluster's mean excess-width curve is scored by cosine similarity (after
mean-centering) to the across-cluster grand mean -- the shape most other
clusters also show. See conversation record: this is an actual, functional
test of whether the shape is load-bearing, not just descriptive.

ADDITIVE ONLY: reads existing checkpoints/*_HVA_seed0_buf250.pt and
results/attention/cross_session_windowed_width_by_cluster_seed0_buf250.npz
(run cross_session_windowed_width_by_cluster.py first if missing), plus each
session's attention_width_windowed_summary.npz. Writes one new json +
one plot, touches nothing else.

Usage:
    python scripts/ablate_head_accuracy.py
"""
import glob
import json
import os
import random
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from data import SessionData
from splits import stratified_trial_split
from model import SpikeTransformer, spikes_to_tokens, collate_tokens
from ablation import forward_with_ablation
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../src')))
from script_utils import (
    set_seed,
)

HERE = os.path.dirname(__file__)
CACHE_DIR = os.path.join(HERE, "..", "cache")
CKPT_DIR = os.path.join(HERE, "..", "checkpoints")
ATTN_DIR = os.path.join(HERE, "..", "results", "attention")
OUT_DIR = os.path.join(HERE, "..", "results", "ablation")

SESSIONS = ["737581020", "739448407", "742951821", "743475441", "744228101", "754312389",
            "754829445", "757970808", "759883607", "763673393", "799864342"]
D_MODEL, N_HEADS, N_LAYERS = 32, 4, 2


def self_test_ablation_matches_forward(model, session_id, d, device):
    """ablate=None must reproduce model.forward()'s logits exactly (up to fp noise)."""
    idx = np.arange(min(8, len(d.spikes)))
    spikes = torch.from_numpy(d.spikes[idx].astype(np.float32)).to(device)
    batch = collate_tokens(spikes_to_tokens(spikes, t0_ms=d.t0_ms))
    batch = {k: v.to(device) for k, v in batch.items()}
    with torch.no_grad():
        logits_real, _ = model(session_id, batch)
        logits_manual = forward_with_ablation(model, session_id, batch, ablate=None)
    max_diff = (logits_real - logits_manual).abs().max().item()
    assert max_diff < 1e-4, f"manual re-implementation diverges from model.forward(): max_diff={max_diff}"
    return max_diff


@torch.no_grad()
def eval_accuracy(model, session_id, d, indices, device, batch_size=16, ablate=None):
    model.eval()
    combined_labels = d.combined_labels()
    correct, total = 0, 0
    for i in range(0, len(indices), batch_size):
        idx = indices[i:i + batch_size]
        spikes = torch.from_numpy(d.spikes[idx].astype(np.float32)).to(device)
        labels = torch.from_numpy(combined_labels[idx]).to(device)
        batch = collate_tokens(spikes_to_tokens(spikes, t0_ms=d.t0_ms))
        batch = {k: v.to(device) for k, v in batch.items()}
        logits = forward_with_ablation(model, session_id, batch, ablate=ablate)
        correct += (logits.argmax(-1) == labels).sum().item()
        total += len(idx)
    return correct / total


def rank_clusters_by_typicality(layer: int):
    """Returns (session -> {'most': head_idx, 'least': head_idx, 'control': head_idx})
    using the consensus cluster assignments + per-session excess_windowed curves."""
    cluster_npz = np.load(os.path.join(ATTN_DIR, "cross_session_windowed_width_by_cluster_seed0_buf250.npz"))
    sessions = list(cluster_npz["sessions"])
    assignments = cluster_npz[f"layer{layer}_assignments"]  # (n_sessions, n_heads) -> cluster id per head

    excess_by_session = {}
    for s in sessions:
        p = os.path.join(ATTN_DIR, f"{s}_HVA_seed0_buf250_{s}", "attention_width_windowed_summary.npz")
        excess_by_session[s] = np.load(p)["excess_windowed"][layer]  # (n_heads, n_bins)

    n_heads = assignments.shape[1]
    cluster_curves = {c: [] for c in range(n_heads)}
    for si, s in enumerate(sessions):
        for head_i, c in enumerate(assignments[si]):
            cluster_curves[c].append(excess_by_session[s][head_i])
    cluster_mean = {c: np.mean(v, axis=0) for c, v in cluster_curves.items() if v}
    grand_mean = np.mean(list(cluster_mean.values()), axis=0)

    def cos_sim(a, b):
        a, b = a - a.mean(), b - b.mean()
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        return float(np.dot(a, b) / (na * nb)) if na > 0 and nb > 0 else 0.0

    cluster_score = {c: cos_sim(m, grand_mean) for c, m in cluster_mean.items()}
    ranked = sorted(cluster_score, key=lambda c: cluster_score[c], reverse=True)
    most_cluster, least_cluster = ranked[0], ranked[-1]
    control_cluster = ranked[len(ranked) // 2]
    print(f"  layer {layer} cluster typicality scores (cosine sim to grand mean): "
          f"{ {c: round(v, 3) for c, v in cluster_score.items()} } "
          f"-> most={most_cluster} least={least_cluster} control={control_cluster}")

    out = {}
    for si, s in enumerate(sessions):
        head_of = {c: [] for c in range(n_heads)}
        for head_i, c in enumerate(assignments[si]):
            head_of[c].append(head_i)
        out[s] = {
            "most": head_of[most_cluster][0] if head_of[most_cluster] else None,
            "least": head_of[least_cluster][0] if head_of[least_cluster] else None,
            "control": head_of[control_cluster][0] if head_of[control_cluster] else None,
        }
    return out, cluster_score


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cpu")

    results = {"layer0": {}, "layer1": {}}
    for layer in range(N_LAYERS):
        print(f"=== layer {layer} ===")
        head_map, cluster_score = rank_clusters_by_typicality(layer)

        per_session = {}
        for s in SESSIONS:
            if s not in head_map or any(v is None for v in head_map[s].values()):
                print(f"  [{s}] skip: incomplete cluster mapping for layer {layer}")
                continue

            cache_path = os.path.join(CACHE_DIR, f"{s}_HVA_buf250.npz")
            d = SessionData.load(cache_path)
            n_classes = d.n_row_classes * d.n_col_classes
            trial_duration_ms = float(d.spikes.shape[-1])

            model = SpikeTransformer(
                d_model=D_MODEL, n_heads=N_HEADS, n_layers=N_LAYERS,
                dim_feedforward=D_MODEL * 2, n_classes=n_classes, dropout=0.0,
                trial_duration_ms=trial_duration_ms,
            ).to(device)
            model.add_session(s, d.n_neurons)
            state = torch.load(os.path.join(CKPT_DIR, f"{s}_HVA_seed0_buf250.pt"), map_location=device)
            model.load_state_dict(state)
            model.eval()

            if layer == 0:  # only need to self-test once per session, not once per layer
                max_diff = self_test_ablation_matches_forward(model, s, d, device)
                print(f"  [{s}] self-test max logit diff (ablate=None vs real forward): {max_diff:.2e}")

            splits = stratified_trial_split(d.combined_labels(), seed=0, val_frac=0.15, test_frac=0.15)
            test_idx = splits.test

            acc_base = eval_accuracy(model, s, d, test_idx, device, ablate=None)
            acc_most = eval_accuracy(model, s, d, test_idx, device, ablate={layer: head_map[s]["most"]})
            acc_least = eval_accuracy(model, s, d, test_idx, device, ablate={layer: head_map[s]["least"]})
            acc_control = eval_accuracy(model, s, d, test_idx, device, ablate={layer: head_map[s]["control"]})

            per_session[s] = {
                "heads": head_map[s], "acc_base": acc_base,
                "acc_most": acc_most, "acc_least": acc_least, "acc_control": acc_control,
                "drop_most": acc_base - acc_most, "drop_least": acc_base - acc_least,
                "drop_control": acc_base - acc_control,
            }
            print(f"  [{s}] base={acc_base:.3f}  most(h{head_map[s]['most']})={acc_most:.3f} "
                  f"(drop={acc_base-acc_most:+.3f})  least(h{head_map[s]['least']})={acc_least:.3f} "
                  f"(drop={acc_base-acc_least:+.3f})  control(h{head_map[s]['control']})={acc_control:.3f} "
                  f"(drop={acc_base-acc_control:+.3f})")

        results[f"layer{layer}"] = {"cluster_score": cluster_score, "per_session": per_session}

    # --- summary across sessions, per layer ---
    summary_lines = []
    fig, axes = plt.subplots(1, N_LAYERS, figsize=(5.5 * N_LAYERS, 4.5), squeeze=False)
    for layer in range(N_LAYERS):
        per_session = results[f"layer{layer}"]["per_session"]
        if not per_session:
            continue
        drops = {k: np.array([v[f"drop_{k}"] for v in per_session.values()]) for k in ["most", "least", "control"]}
        line = f"layer {layer} (n={len(per_session)} sessions): "
        for k in ["most", "least", "control"]:
            m, sem = drops[k].mean(), drops[k].std(ddof=1) / np.sqrt(len(drops[k])) if len(drops[k]) > 1 else 0.0
            line += f"{k}-typical drop={m:+.4f}±{sem:.4f}  "
        print(line)
        summary_lines.append(line)

        ax = axes[0][layer]
        labels = ["most\ntypical", "least\ntypical", "control"]
        means = [drops[k].mean() for k in ["most", "least", "control"]]
        sems = [drops[k].std(ddof=1) / np.sqrt(len(drops[k])) if len(drops[k]) > 1 else 0.0 for k in ["most", "least", "control"]]
        ax.bar(labels, means, yerr=sems, capsize=4, color=["#d62728", "#1f77b4", "#7f7f7f"])
        ax.axhline(0, color="black", lw=0.8)
        ax.set_ylabel("test accuracy drop\n(baseline - ablated)")
        ax.set_title(f"layer {layer}: uniform-attention head ablation\n(n={len(per_session)} sessions, mean ± SEM)")

    fig.tight_layout()
    fig_path = os.path.join(OUT_DIR, "head_ablation_accuracy.png")
    fig.savefig(fig_path, dpi=130, bbox_inches="tight")
    print(f"saved {fig_path}")

    out_json = os.path.join(OUT_DIR, "head_ablation_accuracy.json")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else o)
    print(f"saved {out_json}")
    with open(os.path.join(OUT_DIR, "head_ablation_summary.txt"), "w") as f:
        f.write("\n".join(summary_lines) + "\n")


if __name__ == "__main__":
    main()
