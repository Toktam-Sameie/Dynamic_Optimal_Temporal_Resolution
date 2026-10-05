"""
Random-init control: saves an UNTRAINED SpikeTransformer "checkpoint" per
session, so the existing, unmodified extraction pipeline
(scripts/plot_attention.py -> scripts/plot_windowed_attention_width.py ->
scripts/cross_session_windowed_width_by_cluster.py) can be run on it exactly
as-is, just pointed at these files instead of a trained checkpoint -- see
conversation record: "if RNN/CNN show a similar pattern, first check whether
an untrained model already shows it before trusting the result."

Same seeding order as scripts/train.py (set_seed(seed) THEN construct
SpikeTransformer THEN add_session): per check_head_alignment.py's docstring,
this means the shared 2-layer/4-head encoder body gets BIT-IDENTICAL initial
weights across every session (only the per-session neuron-embedding table,
allocated after, differs) -- so this is a fair "architecture alone, no
training" baseline directly comparable across sessions, same as the real
checkpoints were at epoch 0.

Filename convention deliberately uses "randinit0" instead of "seed0" (e.g.
checkpoints/<session>_HVA_randinit0_buf250.pt) so the downstream extraction
dirs it produces (results/attention/<session>_HVA_randinit0_buf250_<session>/)
do NOT match the "*_HVA_seed0_buf250_*" glob every real-condition script
uses -- guarantees zero risk of a random-init session silently entering the
real cross-session aggregate.

Usage:
    python scripts/make_random_init_checkpoints.py --sessions 737581020,739448407,743475441,744228101,754312389,754829445,759883607,763673393,799864342
"""
import argparse
import os
import random
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from data import SessionData
from model import SpikeTransformer
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../src')))
from script_utils import (
    set_seed,
)

HERE = os.path.dirname(__file__)
CACHE_DIR = os.path.join(HERE, "..", "cache")
CKPT_DIR = os.path.join(HERE, "..", "checkpoints")


def main(args):
    sessions = args.sessions.split(",")
    os.makedirs(CKPT_DIR, exist_ok=True)
    cache_suffix = f"_buf{args.buffer_ms}" if args.buffer_ms else ""

    for sid in sessions:
        cache_path = os.path.join(CACHE_DIR, f"{sid}_{args.region}{cache_suffix}.npz")
        d = SessionData.load(cache_path)
        trial_duration_ms = float(d.spikes.shape[-1])

        set_seed(args.seed)  # fresh, identical RNG state before every construction -- see module docstring
        model = SpikeTransformer(
            d_model=args.d_model, n_heads=args.n_heads, n_layers=args.n_layers,
            dim_feedforward=args.d_model * 2, n_classes=81, dropout=args.dropout,
            trial_duration_ms=trial_duration_ms,
        )
        model.add_session(sid, d.n_neurons)  # after construction -- consumes RNG, but only the shared body matters for cross-session comparability

        out_path = os.path.join(CKPT_DIR, f"{sid}_{args.region}_randinit{args.seed}{cache_suffix}.pt")
        torch.save(model.state_dict(), out_path)
        print(f"saved {out_path} (n_neurons={d.n_neurons}, trial_duration_ms={trial_duration_ms})")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--sessions", required=True, help="comma-separated session ids")
    p.add_argument("--region", default="HVA")
    p.add_argument("--buffer-ms", type=int, default=250)
    p.add_argument("--seed", type=int, default=0, help="RNG seed for the random init -- NOT a trained-weight seed")
    p.add_argument("--d-model", type=int, default=32)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--n-layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.1)
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
