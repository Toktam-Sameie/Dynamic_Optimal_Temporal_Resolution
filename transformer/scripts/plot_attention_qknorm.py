"""
Heatmap visualization for the QK-norm, no-softmax model (src/model_qknorm.py,
scripts/train_qknorm_attention.py) -- 4 layers x 1 head, trained on the
plain 250ms (buffer_ms=0) cache.

Unlike scripts/extract_attention_logits.py (which had to manually
reimplement the forward pass to pull pre-softmax scores out of a model that
never exposes them), SpikeTransformerQKNorm.forward() already returns the
real, signed, never-softmaxed weight as attn_maps directly -- the same
object the model used at training time -- so this reuses
src/attention.py's extract_attention_batch()/AttentionAccumulator completely
unmodified, exactly like scripts/plot_attention.py does for the softmax
baseline. Only the plotting needs to change (diverging colormap centered at
0, since these are genuinely signed and unbounded rather than a [0,1]
probability).

For every session with a checkpoints/{session}_HVA_seed0_qknorm.pt (i.e.
scripts/train_qknorm_attention.py has finished for it), this:
  1. Runs all test-split trials through the model, accumulating
     token_token_mean (n_layers=4, n_heads=1, n_bins, n_bins).
  2. Saves results/attention/{session}_HVA_seed0_qknorm_{session}/attention_summary.npz
     and a heatmap PNG in the same directory.
  3. For EXAMPLE_SESSION only, also copies the heatmap into
     results/paper_figures/12_attention_qknorm_heatmap_example_session<id>.png.

Usage:
    python scripts/plot_attention_qknorm.py
"""
import glob
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from data import SessionData
from splits import stratified_trial_split
from model_qknorm import SpikeTransformerQKNorm
from attention import AttentionAccumulator, bin_centers_of, extract_attention_batch, time_bin_edges

CACHE_DIR = os.path.join(HERE, "..", "cache")
CKPT_DIR = os.path.join(HERE, "..", "checkpoints")
OUT_DIR = os.path.join(HERE, "..", "results", "attention")
FIGURES_DIR = os.path.join(HERE, "..", "results", "paper_figures")

REGION = "HVA"
SEED = 0
D_MODEL, N_HEADS, N_LAYERS = 32, 1, 4
BATCH_SIZE = 16
BIN_MS = 10.0
VAL_FRAC, TEST_FRAC = 0.15, 0.15
EXAMPLE_SESSION = "744228101"

CKPT_PATTERN = re.compile(r"^(\d+)_HVA_seed0_qknorm\.pt$")


def discover_sessions():
    sessions = []
    for path in sorted(glob.glob(os.path.join(CKPT_DIR, "*_HVA_seed0_qknorm.pt"))):
        m = CKPT_PATTERN.match(os.path.basename(path))
        if m:
            sessions.append(m.group(1))
    return sessions


def load_model(session_id, n_neurons, trial_duration_ms, device):
    model = SpikeTransformerQKNorm(
        d_model=D_MODEL, n_heads=N_HEADS, n_layers=N_LAYERS,
        dim_feedforward=D_MODEL * 2, n_classes=81, dropout=0.0, trial_duration_ms=trial_duration_ms,
    ).to(device)
    model.add_session(session_id, n_neurons)
    state = torch.load(os.path.join(CKPT_DIR, f"{session_id}_HVA_seed0_qknorm.pt"), map_location=device)
    model.load_state_dict(state)
    model.eval()
    return model


def plot_heatmap(mean, bin_centers, title, out_path):
    n_layers, n_heads = mean.shape[:2]
    vmax = np.nanpercentile(np.abs(mean), 99) or 1.0
    fig, axes = plt.subplots(n_layers, n_heads, figsize=(3.6 * n_heads, 3.2 * n_layers), squeeze=False)
    im = None
    for l in range(n_layers):
        for h in range(n_heads):
            ax = axes[l][h]
            im = ax.imshow(
                mean[l, h], origin="lower", cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                extent=[bin_centers[0], bin_centers[-1], bin_centers[0], bin_centers[-1]],
            )
            ax.set_title(f"layer {l} head {h}", fontsize=9)
            ax.set_xlabel("key time (ms)")
            if h == 0:
                ax.set_ylabel("query time (ms)")
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.7, label="mean attention weight (signed, no softmax)")
    fig.suptitle(title, fontsize=10)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_session(session_id, device):
    cache_path = os.path.join(CACHE_DIR, f"{session_id}_{REGION}.npz")  # buffer_ms=0, plain 250ms cache
    d = SessionData.load(cache_path)
    splits = stratified_trial_split(d.combined_labels(), seed=SEED, val_frac=VAL_FRAC, test_frac=TEST_FRAC)
    test_idx = splits.test

    model = load_model(session_id, d.n_neurons, float(d.spikes.shape[-1]), device)

    trial_duration_ms = float(d.spikes.shape[-1])
    edges = time_bin_edges(trial_duration_ms=trial_duration_ms, bin_ms=BIN_MS, start_ms=d.t0_ms)
    centers = bin_centers_of(edges)
    acc = AttentionAccumulator(n_layers=N_LAYERS, n_heads=N_HEADS, n_bins=len(centers))

    for i in range(0, len(test_idx), BATCH_SIZE):
        idx = test_idx[i : i + BATCH_SIZE]
        spikes = torch.from_numpy(d.spikes[idx].astype(np.float32))
        attn_maps, tokens = extract_attention_batch(model, session_id, spikes, device, t0_ms=d.t0_ms)
        acc.add_batch(attn_maps, tokens, edges)

    result = acc.finalize()
    session_dir = os.path.join(OUT_DIR, f"{session_id}_HVA_seed0_qknorm_{session_id}")
    os.makedirs(session_dir, exist_ok=True)
    np.savez(
        os.path.join(session_dir, "attention_summary.npz"),
        token_token_mean=result["token_token_mean"], bin_centers=centers, n_trials=result["n_trials"],
    )
    out_path = os.path.join(session_dir, "token_token_heatmap.png")
    plot_heatmap(
        result["token_token_mean"], centers,
        f"session {session_id} / {REGION} -- QK-norm, no-softmax attention (4 layers x 1 head)\n"
        f"avg over {result['n_trials']} test trials",
        out_path,
    )
    print(f"  [{session_id}] {result['n_trials']} test trials -> {out_path}")

    if session_id == EXAMPLE_SESSION:
        os.makedirs(FIGURES_DIR, exist_ok=True)
        fig_path = os.path.join(FIGURES_DIR, f"12_attention_qknorm_heatmap_example_session{session_id}.png")
        plot_heatmap(
            result["token_token_mean"], centers,
            f"session {session_id} / {REGION} -- QK-norm, no-softmax attention (4 layers x 1 head)\n"
            f"avg over {result['n_trials']} test trials",
            fig_path,
        )
        print(f"  [{session_id}] saved example -> {fig_path}")


def main():
    device = torch.device("cpu")
    sessions = discover_sessions()
    print(f"{len(sessions)} qknorm checkpoints found: {sessions}")
    for sid in sessions:
        run_session(sid, device)


if __name__ == "__main__":
    main()
