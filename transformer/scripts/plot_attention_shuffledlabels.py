"""
Attention extraction for the shuffled-stimulus-labels control checkpoints
(scripts/train_shuffled_labels.py), mirroring scripts/plot_attention_shuffled.py's
structure but for the OTHER control -- labels are shuffled, spikes are not
(the reverse of shuffledspikes, where spikes are shuffled and labels are not).

Why this needs its own script instead of reusing plot_attention.py directly:
attention itself never looks at labels, so extraction would "just work" if
all we needed was to run spikes through the model -- BUT
train_shuffled_labels.py computes its train/val/test split by calling
stratified_trial_split() on the ALREADY-SHUFFLED labels (see its shuffle_labels()
call, applied before the split). Since stratified_trial_split() groups trial
indices by label value, shuffling the labels first changes which trial
indices land in which split, even for the same --split-seed. Reusing
plot_attention.py's plain (real-label) split would extract attention on a
DIFFERENT set of trials than the checkpoint's own held-out test set --
possibly including trials the model trained on. This script reproduces the
exact same shuffle_labels(seed) call before splitting, so "test" here means
the same trials train_shuffled_labels.py called test.

Spikes are never touched -- only row_labels/col_labels are permuted, exactly
like train_shuffled_labels.py. combined_labels() is only used to drive the
split; nothing about the actual attention extraction path differs from
plot_attention.py.

Per (checkpoint, session), saves under
results/attention/<checkpoint_name>_<session_id>/ -- same file set as
plot_attention.py's run_session() (token_token_heatmap.png,
cls_attention_curve.png, lag_attention_curve.png, attention_width_curve.png,
attention_width_excess_curve.png, attention_summary.npz).

Usage:
    python scripts/plot_attention_shuffledlabels.py \\
        --checkpoint checkpoints/763673393_HVA_shuffledlabels_seed0_buf250.pt \\
        --session 763673393 --region HVA --seed 0 --buffer-ms 250
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from data import SessionData
from splits import stratified_trial_split
from attention import (
    AttentionAccumulator,
    attention_vs_lag,
    attention_width_excess,
    attention_width_per_query,
    bin_centers_of,
    extract_attention_batch,
    time_bin_edges,
)

HERE = os.path.dirname(__file__)
CACHE_DIR = os.path.join(HERE, "..", "cache")
sys.path.insert(0, HERE)
from plot_attention import (  # noqa: E402
    load_model, plot_token_token, plot_cls_curve, plot_lag_curve,
    plot_attention_width_curve, plot_attention_width_excess_curve,
)
from train_shuffled_labels import shuffle_labels  # noqa: E402 -- the exact same shuffle used at train time


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() and args.device != "cpu" else "cpu")
    print(f"device: {device}")

    cache_suffix = f"_buf{args.buffer_ms}" if args.buffer_ms else ""
    cache_path = os.path.join(CACHE_DIR, f"{args.session}_{args.region}{cache_suffix}.npz")
    d = SessionData.load(cache_path)

    # --- the one step that differs from plot_attention.py: reproduce the exact label shuffle
    # train_shuffled_labels.py used, so the split below lands on the same test trials. ---
    d.row_labels, d.col_labels = shuffle_labels(d.row_labels, d.col_labels, seed=args.seed)
    print(f"[{args.session}] shuffled trial<->label correspondence, seed={args.seed} (matches train_shuffled_labels.py's shuffle; spikes untouched)")

    model = load_model(
        args.checkpoint, [args.session], {args.session: d.n_neurons},
        args.d_model, args.n_heads, args.n_layers, device, trial_duration_ms=float(d.spikes.shape[-1]),
    )
    ckpt_name = os.path.splitext(os.path.basename(args.checkpoint))[0]
    out_root = os.path.join(HERE, "..", "results", "attention")
    os.makedirs(out_root, exist_ok=True)

    split_seed = args.seed if args.split_seed is None else args.split_seed
    splits = stratified_trial_split(d.combined_labels(), seed=split_seed, val_frac=args.val_frac, test_frac=args.test_frac)
    test_idx = splits.test
    print(f"[{args.session}] evaluating attention on {len(test_idx)} test trials, t0_ms={d.t0_ms}")

    edges = time_bin_edges(trial_duration_ms=float(d.spikes.shape[-1]), bin_ms=args.bin_ms, start_ms=d.t0_ms)
    centers = bin_centers_of(edges)
    acc = AttentionAccumulator(n_layers=args.n_layers, n_heads=args.n_heads, n_bins=len(centers))

    for i in range(0, len(test_idx), args.batch_size):
        idx = test_idx[i : i + args.batch_size]
        spikes = torch.from_numpy(d.spikes[idx].astype(np.float32))
        attn_maps, tokens = extract_attention_batch(model, args.session, spikes, device, t0_ms=d.t0_ms)
        acc.add_batch(attn_maps, tokens, edges)

    result = acc.finalize()
    session_dir = os.path.join(out_root, f"{ckpt_name}_{args.session}")
    os.makedirs(session_dir, exist_ok=True)

    plot_token_token(
        result["token_token_mean"], centers,
        f"{ckpt_name} / session {args.session} / {args.region} (shuffled labels)\ntoken-token attention (avg over {result['n_trials']} test trials)",
        os.path.join(session_dir, "token_token_heatmap.png"),
    )
    plot_cls_curve(
        result["cls_mean"], centers,
        f"{ckpt_name} / session {args.session} / {args.region} (shuffled labels)\nCLS->token attention vs time",
        os.path.join(session_dir, "cls_attention_curve.png"),
    )
    lag = attention_vs_lag(result["token_token_mean"], centers)
    plot_lag_curve(lag, f"{ckpt_name} / session {args.session} / {args.region} (shuffled labels)", os.path.join(session_dir, "lag_attention_curve.png"))
    width = attention_width_per_query(result["token_token_mean"], centers)
    plot_attention_width_curve(width, centers, f"{ckpt_name} / session {args.session} / {args.region} (shuffled labels)", os.path.join(session_dir, "attention_width_curve.png"))
    excess = attention_width_excess(width, centers)
    plot_attention_width_excess_curve(excess, centers, f"{ckpt_name} / session {args.session} / {args.region} (shuffled labels)", os.path.join(session_dir, "attention_width_excess_curve.png"))

    np.savez(
        os.path.join(session_dir, "attention_summary.npz"),
        token_token_mean=result["token_token_mean"], cls_mean=result["cls_mean"],
        bin_centers=centers, n_trials=result["n_trials"],
        attention_width_per_query=width, attention_width_excess=excess, **lag,
    )
    print(f"  saved plots -> {session_dir}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--session", required=True)
    p.add_argument("--region", required=True)
    p.add_argument("--buffer-ms", type=int, default=0,
                    help="must match the --buffer-ms the checkpoint was trained with -- loads "
                         "cache/{session}_{region}_buf{N}.npz instead of the plain cache.")
    p.add_argument("--seed", type=int, default=0, help="must match the --seed the checkpoint was trained with (weight init AND label-shuffle draw)")
    p.add_argument("--split-seed", type=int, default=None)
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--test-frac", type=float, default=0.15)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--bin-ms", type=float, default=10.0)
    p.add_argument("--d-model", type=int, default=32)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--n-layers", type=int, default=2)
    p.add_argument("--device", default="auto", choices=["auto", "cpu"])
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
