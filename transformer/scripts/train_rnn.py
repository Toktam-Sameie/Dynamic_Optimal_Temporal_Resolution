"""
RNN (LSTM) baseline training -- SpikeLSTM vs. the same logistic-regression
baseline as scripts/train.py. See scripts/train_cnn.py's docstring for the
shared rationale (this is a comparison model for the attention-vs-lag
analysis, not meant to beat SpikeTransformer's accuracy) and
src/model_rnn.py's docstring for why SpikeLSTM is causal (unlike
SpikeTransformer/SpikeCNN) and why it's a hand-rolled cell loop (needed for
scripts/extract_forget_gate.py).

Cost warning: the per-timestep Python loop in SpikeLSTM.forward() is much
slower than SpikeTransformer/SpikeCNN's fully vectorized forward passes,
especially at buffer-ms=250 (T=750) on CPU-only training. Validate on the
un-buffered cache (--buffer-ms 0, T=250) or with --epochs reduced before
committing a long sbatch run at buf250.

Usage:
    python scripts/train_rnn.py --session 763673393 --region VISp --seed 0
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from data import SessionData
from splits import stratified_trial_split
from model_rnn import SpikeLSTM
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../src')))
from script_utils import (
    set_seed,
    _row_col_metrics,
    run_logreg_baseline,
    make_batches,
    _loss,
)

HERE = os.path.dirname(__file__)


@torch.no_grad()
def evaluate(model, d: SessionData, indices: np.ndarray, batch_size: int, device, aux_weight: float):
    model.eval()
    n_total, loss_sum = 0, 0.0
    all_pred = []
    combined_labels = d.combined_labels()
    for i in range(0, len(indices), batch_size):
        idx = indices[i : i + batch_size]
        spikes = torch.from_numpy(d.spikes[idx].astype(np.float32)).to(device)
        labels = torch.from_numpy(combined_labels[idx]).to(device)
        main_logits, step_logits = model(spikes)
        loss, _, _ = _loss(main_logits, step_logits, labels, aux_weight)
        loss_sum += loss.item() * len(idx)
        all_pred.append(main_logits.argmax(-1).cpu().numpy())
        n_total += len(idx)
    pred = np.concatenate(all_pred)
    metrics = _row_col_metrics(pred, d.row_labels[indices], d.col_labels[indices], d.n_col_classes)
    metrics["loss"] = loss_sum / n_total
    return metrics


def train(args):
    split_seed = args.seed if args.split_seed is None else args.split_seed
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and args.device != "cpu" else "cpu")
    print(f"device: {device}")

    cache_suffix = f"_buf{args.buffer_ms}" if args.buffer_ms else ""
    cache_path = os.path.join(HERE, "..", "cache", f"{args.session}_{args.region}{cache_suffix}.npz")
    d = SessionData.load(cache_path)
    n_classes = d.n_row_classes * d.n_col_classes
    print(f"loaded {cache_path}: {d.spikes.shape}, {n_classes} flat classes, {d.n_neurons} neurons, t0_ms={d.t0_ms}")

    print(f"seed={args.seed} (weight init/batch order)  split_seed={split_seed} (trial split)")
    splits = stratified_trial_split(d.combined_labels(), seed=split_seed, val_frac=args.val_frac, test_frac=args.test_frac)
    print(f"split sizes: train={len(splits.train)} val={len(splits.val)} test={len(splits.test)}")

    t0 = time.time()
    baseline_acc = run_logreg_baseline(d, splits)
    print(f"[baseline: total-spike-count logistic regression] acc={baseline_acc} ({time.time()-t0:.1f}s)")

    model = SpikeLSTM(
        n_neurons=d.n_neurons,
        d_model=args.d_model,
        n_classes=n_classes,
        dropout=args.dropout,
    ).to(device)

    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    rng = np.random.default_rng(args.seed)

    history = []
    best_val_loss = float("inf")
    best_state = None
    best_epoch = -1
    epochs_since_improve = 0
    t0 = time.time()
    combined_labels = d.combined_labels()

    for epoch in range(args.epochs):
        model.train()
        for idx in make_batches(splits.train, args.batch_size, rng):
            spikes = torch.from_numpy(d.spikes[idx].astype(np.float32)).to(device)
            labels = torch.from_numpy(combined_labels[idx]).to(device)
            main_logits, step_logits = model(spikes)
            loss, _, _ = _loss(main_logits, step_logits, labels, args.aux_weight)
            opt.zero_grad()
            loss.backward()
            # Gradient clipping: near-mandatory for BPTT over a long unrolled
            # recurrence (T=750 here) -- without it, a first real run failed
            # to learn (test acc stayed at chance, see conversation record),
            # consistent with exploding/vanishing gradients through 750
            # sequential steps. train.py/train_cnn.py don't need this (no
            # comparable unrolled depth).
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()

        train_metrics = evaluate(model, d, splits.train, args.batch_size, device, args.aux_weight)
        val_metrics = evaluate(model, d, splits.val, args.batch_size, device, args.aux_weight)
        history.append({"epoch": epoch, "train": train_metrics, "val": val_metrics})

        if val_metrics["loss"] < best_val_loss - args.min_delta:
            best_val_loss = val_metrics["loss"]
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_since_improve = 0
        else:
            epochs_since_improve += 1

        if epoch % max(1, args.epochs // 20) == 0 or epoch == args.epochs - 1:
            print(
                f"epoch {epoch:4d}  train_loss={train_metrics['loss']:.3f} train_loc={train_metrics['location_acc']:.3f}  "
                f"val_loss={val_metrics['loss']:.3f} val_loc={val_metrics['location_acc']:.3f}"
            )

        if args.patience > 0 and epochs_since_improve >= args.patience:
            print(f"early stopping at epoch {epoch} (no val_loss improvement for {args.patience} epochs)")
            break

    elapsed = time.time() - t0
    print(f"training took {elapsed:.1f}s for {epoch + 1} epochs (best epoch {best_epoch})")

    model.load_state_dict(best_state)
    test_metrics = evaluate(model, d, splits.test, args.batch_size, device, args.aux_weight)
    print(f"[model, best-val checkpoint from epoch {best_epoch}] test_loss={test_metrics['loss']:.3f} test_loc={test_metrics['location_acc']:.3f}")

    split_suffix = "" if split_seed == args.seed else f"_split{split_seed}"
    buffer_suffix = f"_buf{args.buffer_ms}" if args.buffer_ms else ""
    run_name = f"{args.session}_{args.region}_seed{args.seed}{split_suffix}{buffer_suffix}_rnn"
    ckpt_dir = os.path.join(HERE, "..", "checkpoints")
    results_dir = os.path.join(HERE, "..", "results")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    torch.save(best_state, os.path.join(ckpt_dir, f"{run_name}.pt"))

    summary = {
        "config": vars(args),
        "session_id": d.session_id,
        "region": d.region,
        "n_neurons": d.n_neurons,
        "t0_ms": d.t0_ms,
        "trial_duration_ms": float(d.spikes.shape[-1]),
        "n_row_classes": d.n_row_classes,
        "n_col_classes": d.n_col_classes,
        "n_classes": n_classes,
        "split_sizes": {"train": len(splits.train), "val": len(splits.val), "test": len(splits.test)},
        "baseline_logreg_acc": baseline_acc,
        "model_test_metrics": test_metrics,
        "best_val_loss": best_val_loss,
        "best_epoch": best_epoch,
        "n_epochs_run": epoch + 1,
        "train_seconds": elapsed,
        "history": history,
    }
    with open(os.path.join(results_dir, f"{run_name}.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"saved checkpoint -> checkpoints/{run_name}.pt")
    print(f"saved summary    -> results/{run_name}.json")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--session", required=True)
    p.add_argument("--region", required=True)
    p.add_argument("--buffer-ms", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--split-seed", type=int, default=None)
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--test-frac", type=float, default=0.15)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--min-delta", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--d-model", type=int, default=64)
    p.add_argument("--aux-weight", type=float, default=0.1,
                    help="weight on the per-timestep auxiliary loss relative to the main trial-level loss "
                         "-- lowered from train_cnn.py's 0.5 default: forcing a confident prediction at "
                         "very early timesteps (when a CAUSAL model has seen almost nothing yet) likely "
                         "fights learning harder here than it did for the non-causal CNN, see conversation record")
    p.add_argument("--grad-clip", type=float, default=1.0,
                    help="max grad norm for clip_grad_norm_ -- see conversation record: a first real run "
                         "with no clipping failed to learn (stayed at chance) over T=750 unrolled steps")
    p.add_argument("--device", default="auto", choices=["auto", "cpu"])
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
