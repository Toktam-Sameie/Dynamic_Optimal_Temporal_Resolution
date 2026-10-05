"""
Extracts the raw PRE-softmax attention scores (QK^T/sqrt(head_dim)) for
every trained "real"-condition seed0/buf250 checkpoint, using
src/attention.py's extract_attention_logits_batch() -- same trained
weights, no retraining, just a different readout at eval time (see
conversation record: "does not use softmax in attention, allow attention
weights to develop any signed value they want -- more useful to compare
attention weights across different keys?").

extract_attention_logits_batch() is verified (at import time here, on the
first session processed) to reproduce model.forward()'s own post-softmax
attention weights exactly, so the additional pre-softmax tensor it returns
can be trusted to come from the actual trained model, not a diverged
reimplementation.

For every session with a checkpoints/{session}_HVA_seed0_buf250.pt (the
same "real" condition used throughout results/attention/*_HVA_seed0_buf250_*,
see scripts/compare_acf_pattern_correlation_by_condition.py), this:
  1. Runs all test-split trials through the model, accumulating the raw
     logits into the SAME AttentionAccumulator class used for post-softmax
     weights (it just averages whatever tensor it's given -- no softmax
     assumption baked in), producing a (n_layers, n_heads, n_bins, n_bins)
     mean-logit heatmap exactly analogous to token_token_mean.
  2. Saves results/attention/{session}_HVA_seed0_buf250_logits_{session}/
     attention_summary_logits.npz (token_token_mean, bin_centers, n_trials).
  3. For EXAMPLE_SESSION only, also plots the raw signed logit heatmap
     (results/paper_figures/10_attention_logit_heatmap_example_session<id>.png)
     -- a diverging colormap centered at 0, since (unlike softmax weights)
     these are genuinely signed and unbounded.

Usage:
    python scripts/extract_attention_logits.py
"""
import glob
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

HERE = os.path.dirname(__file__)
import sys
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from data import SessionData
from splits import stratified_trial_split
from model import SpikeTransformer
from attention import (
    AttentionAccumulator,
    bin_centers_of,
    extract_attention_batch,
    extract_attention_logits_batch,
    time_bin_edges,
)

CACHE_DIR = os.path.join(HERE, "..", "cache")
CKPT_DIR = os.path.join(HERE, "..", "checkpoints")
OUT_DIR = os.path.join(HERE, "..", "results", "attention")
FIGURES_DIR = os.path.join(HERE, "..", "results", "paper_figures")

REGION = "HVA"
SEED = 0
D_MODEL, N_HEADS, N_LAYERS = 32, 4, 2
BATCH_SIZE = 16
BIN_MS = 10.0
VAL_FRAC, TEST_FRAC = 0.15, 0.15
EXAMPLE_SESSION = "744228101"  # same session used for the earlier epoch-attn-corr pilot figures

CKPT_PATTERN = re.compile(r"^(\d+)_HVA_seed0_buf250\.pt$")


def discover_sessions():
    sessions = []
    for path in sorted(glob.glob(os.path.join(CKPT_DIR, "*_HVA_seed0_buf250.pt"))):
        m = CKPT_PATTERN.match(os.path.basename(path))
        if m:
            sessions.append(m.group(1))
    return sessions


def load_model(session_id, n_neurons, trial_duration_ms, device):
    model = SpikeTransformer(
        d_model=D_MODEL, n_heads=N_HEADS, n_layers=N_LAYERS,
        dim_feedforward=D_MODEL * 2, n_classes=81, dropout=0.0, trial_duration_ms=trial_duration_ms,
    ).to(device)
    model.add_session(session_id, n_neurons)
    state = torch.load(os.path.join(CKPT_DIR, f"{session_id}_HVA_seed0_buf250.pt"), map_location=device)
    model.load_state_dict(state)
    model.eval()
    return model


def self_check(model, session_id, d, device):
    """Confirms extract_attention_logits_batch()'s manual reimplementation
    matches model.forward()'s own post-softmax weights on real data before
    trusting the logits it also returns -- see src/attention.py docstring."""
    spikes = torch.from_numpy(d.spikes[:4].astype(np.float32))
    attn_ref, _ = extract_attention_batch(model, session_id, spikes, device, t0_ms=d.t0_ms)
    _, attn_manual, _ = extract_attention_logits_batch(model, session_id, spikes, device, t0_ms=d.t0_ms)
    max_diff = max((r - m).abs().max().item() for r, m in zip(attn_ref, attn_manual))
    assert max_diff < 1e-4, f"logit-extraction self-check FAILED for {session_id}: max diff {max_diff}"
    print(f"  [{session_id}] self-check ok (manual-vs-forward max diff {max_diff:.2e})")


def plot_logit_heatmap(mean, bin_centers, title, out_path):
    n_layers, n_heads = mean.shape[:2]
    vmax = np.nanpercentile(np.abs(mean), 99) or 1.0
    fig, axes = plt.subplots(n_layers, n_heads, figsize=(3.2 * n_heads, 3.2 * n_layers), squeeze=False)
    im = None
    for l in range(n_layers):
        for h in range(n_heads):
            ax = axes[l][h]
            im = ax.imshow(
                mean[l, h], origin="lower", cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                extent=[bin_centers[0], bin_centers[-1], bin_centers[0], bin_centers[-1]],
            )
            ax.set_title(f"layer {l} head {h}", fontsize=9)
            if l == n_layers - 1:
                ax.set_xlabel("key time (ms)")
            if h == 0:
                ax.set_ylabel("query time (ms)")
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.6, label="mean pre-softmax score (logit)")
    fig.suptitle(title, fontsize=10)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_session(session_id, device):
    cache_path = os.path.join(CACHE_DIR, f"{session_id}_{REGION}_buf250.npz")
    d = SessionData.load(cache_path)
    splits = stratified_trial_split(d.combined_labels(), seed=SEED, val_frac=VAL_FRAC, test_frac=TEST_FRAC)
    test_idx = splits.test

    model = load_model(session_id, d.n_neurons, float(d.spikes.shape[-1]), device)
    self_check(model, session_id, d, device)

    trial_duration_ms = float(d.spikes.shape[-1])
    edges = time_bin_edges(trial_duration_ms=trial_duration_ms, bin_ms=BIN_MS, start_ms=d.t0_ms)
    centers = bin_centers_of(edges)
    acc = AttentionAccumulator(n_layers=N_LAYERS, n_heads=N_HEADS, n_bins=len(centers))

    for i in range(0, len(test_idx), BATCH_SIZE):
        idx = test_idx[i : i + BATCH_SIZE]
        spikes = torch.from_numpy(d.spikes[idx].astype(np.float32))
        logit_maps, _, tokens = extract_attention_logits_batch(model, session_id, spikes, device, t0_ms=d.t0_ms)
        acc.add_batch(logit_maps, tokens, edges)

    result = acc.finalize()
    session_dir = os.path.join(OUT_DIR, f"{session_id}_HVA_seed0_buf250_logits_{session_id}")
    os.makedirs(session_dir, exist_ok=True)
    np.savez(
        os.path.join(session_dir, "attention_summary_logits.npz"),
        token_token_mean=result["token_token_mean"], bin_centers=centers, n_trials=result["n_trials"],
    )
    print(f"  [{session_id}] {result['n_trials']} test trials -> {session_dir}/attention_summary_logits.npz")

    if session_id == EXAMPLE_SESSION:
        os.makedirs(FIGURES_DIR, exist_ok=True)
        plot_logit_heatmap(
            result["token_token_mean"], centers,
            f"session {session_id} / {REGION} -- PRE-softmax attention score (logit)\n"
            f"avg over {result['n_trials']} test trials",
            os.path.join(FIGURES_DIR, f"10_attention_logit_heatmap_example_session{session_id}.png"),
        )
        print(f"  [{session_id}] saved example heatmap -> {FIGURES_DIR}/10_attention_logit_heatmap_example_session{session_id}.png")


def main():
    device = torch.device("cpu")
    sessions = discover_sessions()
    print(f"{len(sessions)} real seed0/buf250 checkpoints found: {sessions}")
    for sid in sessions:
        run_session(sid, device)


if __name__ == "__main__":
    main()
