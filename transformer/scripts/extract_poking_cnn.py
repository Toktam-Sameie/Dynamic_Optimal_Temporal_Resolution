"""
Poking-based temporal-lag extraction for a trained SpikeCNN checkpoint --
see src/poking.py's module docstring for the method, and
scripts/plot_attention.py for the Transformer equivalent this is meant to
be comparable with (same bin_ms convention, same summary metrics via
src/poking.py's importance_vs_lag(), which mirrors src/attention.py's
attention_vs_lag()).

SpikeCNN is non-causal (see src/model_cnn.py's docstring), so poking here
does NOT skip future poke windows -- unlike scripts/extract_poking_rnn.py.

Usage:
    python scripts/extract_poking_cnn.py --checkpoint checkpoints/763673393_HVA_seed0_buf250_cnn.pt \
        --session 763673393 --region HVA --buffer-ms 250 --seed 0
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from data import SessionData
from splits import stratified_trial_split
from model_cnn import SpikeCNN
from poking import compute_psth, poking_importance, importance_vs_lag

HERE = os.path.dirname(__file__)


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() and args.device != "cpu" else "cpu")

    cache_suffix = f"_buf{args.buffer_ms}" if args.buffer_ms else ""
    cache_path = os.path.join(HERE, "..", "cache", f"{args.session}_{args.region}{cache_suffix}.npz")
    d = SessionData.load(cache_path)
    n_classes = d.n_row_classes * d.n_col_classes

    split_seed = args.seed if args.split_seed is None else args.split_seed
    splits = stratified_trial_split(d.combined_labels(), seed=split_seed, val_frac=args.val_frac, test_frac=args.test_frac)
    test_idx = splits.test if args.max_trials is None else splits.test[: args.max_trials]
    print(f"loaded {cache_path}: {d.spikes.shape}, using {len(test_idx)} test trials")

    model = SpikeCNN(
        n_neurons=d.n_neurons, d_model=args.d_model, n_layers=args.n_layers,
        kernel_size=args.kernel_size, n_classes=n_classes,
    ).to(device)
    state = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(state)

    psth = compute_psth(d.spikes[splits.train])  # baseline from TRAIN only -- see poking.py docstring
    labels = d.combined_labels()

    importance, query_times, windows = poking_importance(
        model, d.spikes[test_idx], labels[test_idx], psth, device,
        poke_bin_ms=args.poke_bin_ms, query_stride=args.query_stride,
        trial_batch_size=args.trial_batch_size, poke_chunk=args.poke_chunk,
        causal=False,
    )
    lag_summary = importance_vs_lag(importance, query_times, windows)
    print(f"mean |lag| = {lag_summary['mean_abs_lag']:.1f} ms, median lag = {lag_summary['median_lag']:.1f} ms")

    out_dir = os.path.join(HERE, "..", "results", "poking")
    os.makedirs(out_dir, exist_ok=True)
    run_name = os.path.splitext(os.path.basename(args.checkpoint))[0]
    out_path = os.path.join(out_dir, f"{run_name}_poking.npz")
    np.savez(
        out_path,
        importance=importance, query_times=query_times,
        window_starts=np.array([s for s, e in windows]), window_ends=np.array([e for s, e in windows]),
        lags=lag_summary["lags"], mass=lag_summary["mass"],
        mean_abs_lag=lag_summary["mean_abs_lag"], median_lag=lag_summary["median_lag"],
        t0_ms=d.t0_ms, n_trials=len(test_idx),
    )
    print(f"saved -> {out_path}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--session", required=True)
    p.add_argument("--region", required=True)
    p.add_argument("--buffer-ms", type=int, default=0)
    p.add_argument("--seed", type=int, default=0, help="must match the --seed used to train the checkpoint")
    p.add_argument("--split-seed", type=int, default=None)
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--test-frac", type=float, default=0.15)
    p.add_argument("--poke-bin-ms", type=int, default=10)
    p.add_argument("--query-stride", type=int, default=5)
    p.add_argument("--trial-batch-size", type=int, default=8)
    p.add_argument("--poke-chunk", type=int, default=10, help="how many poke windows to batch into one forward call")
    p.add_argument("--max-trials", type=int, default=None, help="cap test trials used (smoke-test use)")
    p.add_argument("--d-model", type=int, default=64)
    p.add_argument("--n-layers", type=int, default=4)
    p.add_argument("--kernel-size", type=int, default=9)
    p.add_argument("--device", default="auto", choices=["auto", "cpu"])
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
