"""
Shuffled-stimulus-labels control (discription.txt's "shuffled stimulus
labels" -- the other required control alongside
scripts/train_shuffled_spikes.py's temporally-shuffled-spikes control),
kept as its own file per the project's separate-files-per-variant convention
-- mirrors scripts/train.py almost exactly, everything below is identical
except the one shuffle step called out below.

Each trial's (row, col) label pair is reassigned to a RANDOMLY DIFFERENT
trial's label (a random permutation of trial indices applied to the labels,
spikes left untouched) -- so every individual label value still appears the
same number of times (the 81-way class balance used for stratified splitting
is unaffected), but the correspondence between a trial's actual neural
response and its label is completely destroyed. If the model (or the
logistic-regression baseline) can still predict "labels" above chance here,
something other than real stimulus-locked signal is leaking through --
e.g. a split-construction artifact, or the model exploiting nuisance
structure correlated with the (shuffled) label assignment by chance. A model
that lands at chance under this control, but well above chance on real
labels, is doing real stimulus decoding; that's the baseline this control is
meant to confirm, before trusting the attention timescales as reflecting
real stimulus-relevant temporal structure rather than architecture-driven
noise.

The shuffle itself is derived from --seed, so a different --seed here means
both a different weight init/batch order (as in train.py) AND a different
random label-permutation draw -- there's no "real" version of this condition
to hold that separate from, same convention as train_shuffled_spikes.py.

Usage:
    python scripts/train_shuffled_labels.py --session 763673393 --region HVA --seed 0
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
from model import SpikeTransformer, spikes_to_tokens, collate_tokens
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../src')))
from script_utils import (
    set_seed,
    _row_col_metrics,
    run_logreg_baseline,
    make_batches,
)

HERE = os.path.dirname(__file__)


def shuffle_labels(row_labels: np.ndarray, col_labels: np.ndarray, seed: int):
    """Randomly permute which trial each (row, col) label pair belongs to.
    Spikes are never touched -- only the trial<->label correspondence is
    destroyed. Each label value's overall frequency is preserved exactly
    (it's the same multiset of labels, just reassigned to different trials),
    so downstream 81-way-stratified splitting still balances the same way.
    """
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(row_labels))
    return row_labels[perm].copy(), col_labels[perm].copy()


@torch.no_grad()
def evaluate(model, d: SessionData, indices: np.ndarray, batch_size: int, device):
    model.eval()
    n_total, loss_sum = 0, 0.0
    all_pred = []
    combined_labels = d.combined_labels()
    for i in range(0, len(indices), batch_size):
        idx = indices[i : i + batch_size]
        spikes = torch.from_numpy(d.spikes[idx].astype(np.float32)).to(device)
        labels = torch.from_numpy(combined_labels[idx]).to(device)
        batch = collate_tokens(spikes_to_tokens(spikes))
        batch = {k: v.to(device) for k, v in batch.items()}
        logits, _ = model(d.session_id, batch)
        loss_sum += F.cross_entropy(logits, labels, reduction="sum").item()
        all_pred.append(logits.argmax(-1).cpu().numpy())
        n_total += len(idx)
    pred = np.concatenate(all_pred)
    metrics = _row_col_metrics(pred, d.row_labels[indices], d.col_labels[indices], d.n_col_classes)
    metrics["loss"] = loss_sum / n_total
    return metrics


def train(args):
    split_seed = args.seed if args.split_seed is None else args.split_seed
    set_seed(args.seed)  # weight init + batch order only -- split_seed governs the split separately below
    device = torch.device("cuda" if torch.cuda.is_available() and args.device != "cpu" else "cpu")
    print(f"device: {device}")

    cache_suffix = f"_buf{args.buffer_ms}" if args.buffer_ms else ""
    cache_path = os.path.join(HERE, "..", "cache", f"{args.session}_{args.region}{cache_suffix}.npz")
    d = SessionData.load(cache_path)
    n_classes = d.n_row_classes * d.n_col_classes
    print(f"loaded {cache_path}: {d.spikes.shape}, {d.n_row_classes}x{d.n_col_classes} grid ({n_classes} flat classes), {d.n_neurons} neurons, t0_ms={d.t0_ms}")
    trial_duration_ms = float(d.spikes.shape[-1])  # 250 for buffer_ms=0; 250+2*buffer_ms otherwise

    # --- the one line that differs from train.py: destroy the trial<->label correspondence ---
    d.row_labels, d.col_labels = shuffle_labels(d.row_labels, d.col_labels, seed=args.seed)
    print(f"shuffled trial<->label correspondence, seed={args.seed} (spikes untouched, label multiset unchanged)")

    # Stratify the split on the (now shuffled) flat (row, col) class, same as train.py/train_shuffled_spikes.py.
    print(f"seed={args.seed} (weight init/batch order/label-shuffle)  split_seed={split_seed} (trial split)")
    splits = stratified_trial_split(d.combined_labels(), seed=split_seed, val_frac=args.val_frac, test_frac=args.test_frac)
    print(f"split sizes: train={len(splits.train)} val={len(splits.val)} test={len(splits.test)}")

    # --- baseline ---
    t0 = time.time()
    baseline_acc = run_logreg_baseline(d, splits)
    print(f"[baseline: total-spike-count logistic regression] acc={baseline_acc} ({time.time()-t0:.1f}s)")

    # --- model ---
    model = SpikeTransformer(
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        dim_feedforward=args.d_model * 2,
        n_classes=n_classes,
        dropout=args.dropout,
        trial_duration_ms=trial_duration_ms,
    ).to(device)
    model.add_session(d.session_id, d.n_neurons)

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
            batch = collate_tokens(spikes_to_tokens(spikes))
            batch = {k: v.to(device) for k, v in batch.items()}

            logits, _ = model(d.session_id, batch)
            loss = F.cross_entropy(logits, labels)
            opt.zero_grad()
            loss.backward()
            opt.step()

        train_metrics = evaluate(model, d, splits.train, args.batch_size, device)
        val_metrics = evaluate(model, d, splits.val, args.batch_size, device)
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
                f"epoch {epoch:4d}  train_loss={train_metrics['loss']:.3f} "
                f"train_loc={train_metrics['location_acc']:.3f} (row={train_metrics['row_acc']:.3f} col={train_metrics['col_acc']:.3f})  "
                f"val_loss={val_metrics['loss']:.3f} val_loc={val_metrics['location_acc']:.3f} "
                f"(row={val_metrics['row_acc']:.3f} col={val_metrics['col_acc']:.3f})"
            )

        if args.patience > 0 and epochs_since_improve >= args.patience:
            print(f"early stopping at epoch {epoch} (no val_loss improvement for {args.patience} epochs)")
            break

    elapsed = time.time() - t0
    print(f"training took {elapsed:.1f}s for {epoch + 1} epochs (best epoch {best_epoch})")

    model.load_state_dict(best_state)
    test_metrics = evaluate(model, d, splits.test, args.batch_size, device)
    print(
        f"[model, best-val checkpoint from epoch {best_epoch}] test_loss={test_metrics['loss']:.3f} "
        f"test_loc={test_metrics['location_acc']:.3f} (row={test_metrics['row_acc']:.3f} col={test_metrics['col_acc']:.3f})"
    )

    # --- save everything reproducibly ---
    split_suffix = "" if split_seed == args.seed else f"_split{split_seed}"
    buffer_suffix = f"_buf{args.buffer_ms}" if args.buffer_ms else ""
    run_name = f"{args.session}_{args.region}_shuffledlabels_seed{args.seed}{split_suffix}{buffer_suffix}"
    ckpt_dir = os.path.join(HERE, "..", "checkpoints")
    results_dir = os.path.join(HERE, "..", "results")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    torch.save(best_state, os.path.join(ckpt_dir, f"{run_name}.pt"))

    summary = {
        "config": vars(args),
        "control": "shuffled_labels",
        "session_id": d.session_id,
        "region": d.region,
        "n_neurons": d.n_neurons,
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
    p.add_argument("--seed", type=int, default=0, help="controls weight init, batch order, AND the label-permutation draw")
    p.add_argument("--split-seed", type=int, default=None,
                    help="controls the train/val/test trial split (stratified_trial_split()); defaults to --seed if unset.")
    p.add_argument("--buffer-ms", type=int, default=0,
                    help="pre/post real-data buffer (see scripts/preprocess.py) -- loads cache/{session}_{region}_buf{N}.npz "
                         "instead of the plain trial-only cache. 0 (default) reproduces the original behavior exactly.")
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--test-frac", type=float, default=0.15)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--patience", type=int, default=20, help="early stop if val_loss doesn't improve for this many epochs (0 disables)")
    p.add_argument("--min-delta", type=float, default=1e-4, help="minimum val_loss improvement to reset patience")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--d-model", type=int, default=32)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--n-layers", type=int, default=2)
    p.add_argument("--device", default="auto", choices=["auto", "cpu"])
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
