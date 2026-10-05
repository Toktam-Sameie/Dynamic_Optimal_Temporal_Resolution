"""
Forget-gate-derived memory-timescale extraction for a trained SpikeLSTM
checkpoint -- the cheap, model-internal (no perturbation needed) RNN
temporal-scale metric discussed in the conversation record: the forget
gate is recomputed from the input at every timestep, same spirit as an
attention weight, unlike the poking method (src/poking.py) which has to
probe the model from outside.

For each hidden unit, the mean forget-gate activation f_bar (averaged over
all test trials and all timesteps) implies a memory time constant via
tau = -1 / ln(f_bar)  [in units of timesteps; multiply by ms-per-timestep
(1.0 here, since spikes are already ms-binned) to get milliseconds].
f_bar near 1 -> long memory (tau large); f_bar near 0 -> short memory (tau
near 0). This is a per-unit, session-level summary -- treat it as a
complementary cross-check against the poking-derived lag width, not a
replacement (see conversation record: it measures internal state
persistence, not "did input at lag L drive the decision at time t").

Usage:
    python scripts/extract_forget_gate.py --checkpoint checkpoints/763673393_HVA_seed0_buf250_rnn.pt \
        --session 763673393 --region HVA --buffer-ms 250 --seed 0
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from data import SessionData
from splits import stratified_trial_split
from model_rnn import SpikeLSTM

HERE = os.path.dirname(__file__)


@torch.no_grad()
def extract_forget_gates(model, spikes: np.ndarray, device, batch_size: int = 8) -> np.ndarray:
    """Returns (n_trials, n_time, d_model) forget-gate activations."""
    model.eval()
    all_gates = []
    for i in range(0, len(spikes), batch_size):
        x = torch.from_numpy(spikes[i : i + batch_size].astype(np.float32)).to(device)
        _, _, gates = model(x, return_gates=True)
        all_gates.append(gates.cpu().numpy())
    return np.concatenate(all_gates, axis=0)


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

    model = SpikeLSTM(n_neurons=d.n_neurons, d_model=args.d_model, n_classes=n_classes).to(device)
    state = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(state)

    gates = extract_forget_gates(model, d.spikes[test_idx], device, batch_size=args.batch_size)  # (n_trials, T, d_model)
    f_bar_per_unit = gates.mean(axis=(0, 1))  # (d_model,) -- mean over trials AND time
    tau_per_unit = -1.0 / np.log(np.clip(f_bar_per_unit, 1e-6, 1 - 1e-6))  # timesteps == ms here

    # also keep the time-resolved population-mean gate (mean over trials and
    # units, per timestep) -- a cheap qualitative check for whether memory
    # persistence itself varies systematically across the trial, analogous
    # to the attention width-excess curve's query-time axis.
    gate_vs_time = gates.mean(axis=(0, 2))  # (T,)

    print(f"forget gate f_bar: mean={f_bar_per_unit.mean():.3f} std={f_bar_per_unit.std():.3f} "
          f"(min={f_bar_per_unit.min():.3f}, max={f_bar_per_unit.max():.3f})")
    print(f"implied tau (ms): mean={tau_per_unit.mean():.1f} median={np.median(tau_per_unit):.1f} "
          f"(min={tau_per_unit.min():.1f}, max={tau_per_unit.max():.1f})")

    out_dir = os.path.join(HERE, "..", "results", "forget_gate")
    os.makedirs(out_dir, exist_ok=True)
    run_name = os.path.splitext(os.path.basename(args.checkpoint))[0]
    out_path = os.path.join(out_dir, f"{run_name}_forget_gate.npz")
    np.savez(
        out_path,
        f_bar_per_unit=f_bar_per_unit,
        tau_per_unit=tau_per_unit,
        gate_vs_time=gate_vs_time,
        t0_ms=d.t0_ms,
        n_trials=len(test_idx),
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
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-trials", type=int, default=None, help="cap test trials used (smoke-test use)")
    p.add_argument("--d-model", type=int, default=64)
    p.add_argument("--device", default="auto", choices=["auto", "cpu"])
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
