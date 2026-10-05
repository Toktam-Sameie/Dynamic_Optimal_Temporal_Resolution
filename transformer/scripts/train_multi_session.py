"""
Multi-session training: ONE shared SpikeTransformer trained jointly across
several sessions of the same region, vs. per-session logistic-regression
baselines. Companion to scripts/train.py (single session) -- that script is
left untouched; this is the separate multi-session path requested so both
remain usable independently.

Why a separate file rather than a --sessions flag on train.py: the training
loop shape is genuinely different (session-homogeneous batches interleaved
across sessions per epoch, per-session splits/baselines/metrics, one shared
checkpoint containing every session's neuron-embedding table), not just an
extra argument -- see src/model.py's SessionNeuronEmbedding docstring for why
a batch must stay single-session (each session has its own, unrelated
neuron-identity embedding table; forward() takes one session_id per call).

Each session keeps its own stratified train/val/test split (computed
independently on its own trials, exactly as in train.py) -- splits are never
mixed across sessions, so no trial from one session's split leaks into
another's. Pooling only happens at the batch-scheduling level: every epoch,
each session contributes its own batches from its own train indices, and
those batches are shuffled together so the optimizer sees an interleaved mix
of sessions, while each batch is still forwarded through the model tagged
with its one session_id.

Usage:
    python scripts/preprocess.py --session 761418226 --region VISp
    python scripts/preprocess.py --session 763673393 --region VISp
    python scripts/train_multi_session.py --region VISp
    # or restrict explicitly:
    python scripts/train_multi_session.py --region VISp --sessions 761418226,763673393
"""
import argparse
import glob
import json
import os
import random
import sys
import time
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from data import SessionData
from splits import stratified_trial_split, Splits
from model import SpikeTransformer, spikes_to_tokens, collate_tokens
# Flat 81-way label (row*9+col) and its metrics are exactly the same
# computation as the single-session script, just applied per session here --
# reuse rather than re-derive. train.py's run_logreg_baseline is generic
# over any SessionData/splits (never touches session_id), so it works
# unchanged as the per-session baseline here too.
from train import _row_col_metrics, run_logreg_baseline
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../src')))
from script_utils import (
    set_seed,
)

HERE = os.path.dirname(__file__)
CACHE_DIR = os.path.join(HERE, "..", "cache")


def discover_sessions(region: str) -> List[str]:
    """All session ids with a prebuilt cache/{session}_{region}.npz."""
    pattern = os.path.join(CACHE_DIR, f"*_{region}.npz")
    sessions = sorted(os.path.basename(p)[: -len(f"_{region}.npz")] for p in glob.glob(pattern))
    return sessions


def make_batches(indices: np.ndarray, batch_size: int, rng: np.random.Generator) -> List[np.ndarray]:
    order = rng.permutation(indices)
    return [order[i : i + batch_size] for i in range(0, len(order), batch_size)]


@torch.no_grad()
def evaluate_session(model, session_id: str, d: SessionData, indices: np.ndarray, batch_size: int, device) -> Dict:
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
        logits, _ = model(session_id, batch)
        loss_sum += F.cross_entropy(logits, labels, reduction="sum").item()
        all_pred.append(logits.argmax(-1).cpu().numpy())
        n_total += len(idx)
    pred = np.concatenate(all_pred)
    metrics = _row_col_metrics(pred, d.row_labels[indices], d.col_labels[indices], d.n_col_classes)
    metrics["loss"] = loss_sum / n_total
    metrics["n"] = n_total
    return metrics


def evaluate_all(model, sessions: Dict[str, SessionData], splits_by_session: Dict[str, Splits], split_name: str, batch_size, device) -> Dict:
    per_session = {}
    total_loss, total_n = 0.0, 0
    for session_id, d in sessions.items():
        idx = getattr(splits_by_session[session_id], split_name)
        m = evaluate_session(model, session_id, d, idx, batch_size, device)
        per_session[session_id] = m
        total_loss += m["loss"] * m["n"]
        total_n += m["n"]
    pooled_loss = total_loss / total_n
    return {"per_session": per_session, "pooled_loss": pooled_loss}


def train(args):
    split_seed = args.seed if args.split_seed is None else args.split_seed
    set_seed(args.seed)  # weight init + batch order only -- split_seed governs the split separately below
    device = torch.device("cuda" if torch.cuda.is_available() and args.device != "cpu" else "cpu")
    print(f"device: {device}")
    print(f"seed={args.seed} (weight init/batch order)  split_seed={split_seed} (per-session trial split)")

    session_ids = args.sessions.split(",") if args.sessions else discover_sessions(args.region)
    if not session_ids:
        raise SystemExit(
            f"no cached sessions found for region={args.region} under {CACHE_DIR} "
            f"(run scripts/preprocess.py --session <id> --region {args.region} first)"
        )
    print(f"sessions for region={args.region}: {session_ids}")

    sessions: Dict[str, SessionData] = {}
    splits_by_session: Dict[str, Splits] = {}
    baseline_by_session: Dict[str, Dict] = {}

    for session_id in session_ids:
        cache_path = os.path.join(CACHE_DIR, f"{session_id}_{args.region}.npz")
        d = SessionData.load(cache_path)
        splits = stratified_trial_split(d.combined_labels(), seed=split_seed, val_frac=args.val_frac, test_frac=args.test_frac)
        print(
            f"  {session_id}: {d.spikes.shape}, {d.n_neurons} neurons, "
            f"split train={len(splits.train)} val={len(splits.val)} test={len(splits.test)}"
        )
        sessions[session_id] = d
        splits_by_session[session_id] = splits
        baseline_by_session[session_id] = run_logreg_baseline(d, splits)
        print(f"    baseline acc: {baseline_by_session[session_id]}")

    # --- shared model, one neuron-embedding table added per session ---
    model = SpikeTransformer(
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        dim_feedforward=args.d_model * 2,
        n_classes=81,  # flat row*9+col, see src/model.py / src/data.py.combined_labels()
        dropout=args.dropout,
        trial_duration_ms=250.0,
    ).to(device)
    for session_id, d in sessions.items():
        model.add_session(session_id, d.n_neurons)

    combined_labels_by_session = {sid: d.combined_labels() for sid, d in sessions.items()}

    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    rng = np.random.default_rng(args.seed)

    history = []
    best_val_loss = float("inf")
    best_state = None
    best_epoch = -1
    epochs_since_improve = 0
    t0 = time.time()

    for epoch in range(args.epochs):
        model.train()
        # Build this epoch's batches per session, then interleave (shuffle)
        # the (session_id, indices) batch list so the optimizer sees a mixed
        # session order -- each individual batch is still single-session.
        epoch_batches = []
        for session_id in session_ids:
            for idx in make_batches(splits_by_session[session_id].train, args.batch_size, rng):
                epoch_batches.append((session_id, idx))
        rng.shuffle(epoch_batches)

        for session_id, idx in epoch_batches:
            d = sessions[session_id]
            spikes = torch.from_numpy(d.spikes[idx].astype(np.float32)).to(device)
            labels = torch.from_numpy(combined_labels_by_session[session_id][idx]).to(device)
            batch = collate_tokens(spikes_to_tokens(spikes))
            batch = {k: v.to(device) for k, v in batch.items()}

            logits, _ = model(session_id, batch)
            loss = F.cross_entropy(logits, labels)
            opt.zero_grad()
            loss.backward()
            opt.step()

        train_eval = evaluate_all(model, sessions, splits_by_session, "train", args.batch_size, device)
        val_eval = evaluate_all(model, sessions, splits_by_session, "val", args.batch_size, device)
        history.append({"epoch": epoch, "train": train_eval, "val": val_eval})

        if val_eval["pooled_loss"] < best_val_loss - args.min_delta:
            best_val_loss = val_eval["pooled_loss"]
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_since_improve = 0
        else:
            epochs_since_improve += 1

        if epoch % max(1, args.epochs // 20) == 0 or epoch == args.epochs - 1:
            val_summary = " | ".join(
                f"{sid}: loc={m['location_acc']:.3f} (row={m['row_acc']:.3f} col={m['col_acc']:.3f})"
                for sid, m in val_eval["per_session"].items()
            )
            print(f"epoch {epoch:4d}  pooled_val_loss={val_eval['pooled_loss']:.3f}  {val_summary}")

        if args.patience > 0 and epochs_since_improve >= args.patience:
            print(f"early stopping at epoch {epoch} (no pooled val_loss improvement for {args.patience} epochs)")
            break

    elapsed = time.time() - t0
    print(f"training took {elapsed:.1f}s for {epoch + 1} epochs (best epoch {best_epoch})")

    model.load_state_dict(best_state)
    test_eval = evaluate_all(model, sessions, splits_by_session, "test", args.batch_size, device)
    print(f"[model, best-val checkpoint from epoch {best_epoch}] pooled_test_loss={test_eval['pooled_loss']:.3f}")
    for sid, m in test_eval["per_session"].items():
        print(f"  {sid}: loc={m['location_acc']:.3f} (row={m['row_acc']:.3f} col={m['col_acc']:.3f})")

    # --- save everything reproducibly ---
    # split_suffix only appears when split_seed diverges from seed, so every
    # existing seed{N}-only run_name/filename stays exactly as it was.
    split_suffix = "" if split_seed == args.seed else f"_split{split_seed}"
    run_name = f"multisession_{args.region}_{'-'.join(session_ids)}_seed{args.seed}{split_suffix}"
    ckpt_dir = os.path.join(HERE, "..", "checkpoints")
    results_dir = os.path.join(HERE, "..", "results")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    torch.save(best_state, os.path.join(ckpt_dir, f"{run_name}.pt"))

    summary = {
        "config": vars(args),
        "sessions": session_ids,
        "region": args.region,
        "n_neurons_per_session": {sid: sessions[sid].n_neurons for sid in session_ids},
        "split_sizes_per_session": {
            sid: {"train": len(splits_by_session[sid].train), "val": len(splits_by_session[sid].val), "test": len(splits_by_session[sid].test)}
            for sid in session_ids
        },
        "baseline_logreg_acc_per_session": baseline_by_session,
        "model_test_eval": test_eval,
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
    p.add_argument("--region", required=True)
    p.add_argument("--sessions", default=None, help="comma-separated session ids; default: auto-discover all cached sessions for --region")
    p.add_argument("--seed", type=int, default=0, help="controls weight init and batch order (set_seed())")
    p.add_argument("--split-seed", type=int, default=None,
                    help="controls each session's train/val/test trial split (stratified_trial_split()); "
                         "defaults to --seed if unset, so existing single-seed runs are unaffected.")
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--test-frac", type=float, default=0.15)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--patience", type=int, default=20, help="early stop if pooled val_loss doesn't improve for this many epochs (0 disables)")
    p.add_argument("--min-delta", type=float, default=1e-4)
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
