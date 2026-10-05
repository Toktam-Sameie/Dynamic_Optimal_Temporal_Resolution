"""
Per-epoch attention-vs-ACF-pattern correlation tracking (real condition only,
PILOT script -- see conversation record: "correlation of attention weights
... from each epoch with the results of temporal scale, separate for each
head and layer").

Runs the exact same training as scripts/train.py (imports its helpers
directly -- no shuffling, same hyperparameters, same splits), but every
--corr-every epochs snapshots the current model and extracts attention on a
subset of the test set to compute, for each (layer, head), the windowed
attention-width-excess curve -- attention_width_windowed_per_query() /
attention_width_windowed_excess() (src/attention.py), same definitions used
by scripts/plot_windowed_attention_width.py, restricted to the display
range [0,250)ms -- then its Pearson correlation with the paper's digitized
Integration-Split ACF/timescale pattern
(results/attention/paper_fig1f_digitized.npz, the same reference
scripts/rank_heads_by_acf_pattern.py compares the FINAL checkpoint against).
This tracks, epoch by epoch, whether/when each head's attention comes to
resemble the independent ACF ground-truth pattern during training -- not
something the final-checkpoint-only pipeline can show.

Requires: buf250 cache (windowed width needs a buffered domain -- see
plot_windowed_attention_width.py's docstring) and
results/attention/paper_fig1f_digitized.npz already built
(scripts/digitize_paper_fig1f.py).

Writes to a run_name with an "_epochcorr" suffix so it never overwrites an
existing real-condition checkpoint/result for the same session/seed/buffer:
  checkpoints/<run_name>_epochcorr.pt          (same best-val checkpoint as train.py would save)
  results/<run_name>_epochcorr.json            (same summary as train.py would save)
  results/<run_name>_epochcorr_attn_corr.json  (NEW: one row per snapshot epoch --
      {"epoch": int, "val_loss": float, "correlation": (n_layers x n_heads) list})

Usage:
    python scripts/train_epoch_attention_corr.py --session 744228101 --region HVA \\
        --seed 0 --buffer-ms 250 --corr-every 5 --corr-max-trials 150
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from data import SessionData
from splits import stratified_trial_split
from model import SpikeTransformer, spikes_to_tokens, collate_tokens
from attention import (
    AttentionAccumulator,
    attention_width_windowed_excess,
    attention_width_windowed_per_query,
    bin_centers_of,
    extract_attention_batch,
    time_bin_edges,
)

HERE = os.path.dirname(__file__)
sys.path.insert(0, HERE)
from train import set_seed, run_logreg_baseline, make_batches, evaluate  # noqa: E402
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../src')))
from script_utils import (
    pearson,
)

OUT_DIR = os.path.join(HERE, "..", "results", "attention")
ACF_PATH = os.path.join(OUT_DIR, "paper_fig1f_digitized.npz")
WINDOW_RADIUS_MS = 125.0
DISPLAY_LO_MS, DISPLAY_HI_MS = 0.0, 250.0


def compute_head_layer_correlations(model, d, eval_idx, args, device, edges, centers, reference):
    acc = AttentionAccumulator(n_layers=args.n_layers, n_heads=args.n_heads, n_bins=len(centers))
    for i in range(0, len(eval_idx), args.batch_size):
        idx = eval_idx[i : i + args.batch_size]
        spikes = torch.from_numpy(d.spikes[idx].astype(np.float32))
        attn_maps, tokens = extract_attention_batch(model, d.session_id, spikes, device, t0_ms=d.t0_ms)
        acc.add_batch(attn_maps, tokens, edges)
    token_token_mean = acc.finalize()["token_token_mean"]

    width = attention_width_windowed_per_query(token_token_mean, centers, window_radius_ms=WINDOW_RADIUS_MS)
    excess = attention_width_windowed_excess(width, centers, window_radius_ms=WINDOW_RADIUS_MS)
    disp = (centers >= DISPLAY_LO_MS) & (centers < DISPLAY_HI_MS)
    excess_disp = excess[:, :, disp]
    assert excess_disp.shape[-1] == len(reference), (
        f"bin-count mismatch: windowed excess curve has {excess_disp.shape[-1]} display bins, "
        f"digitized ACF pattern has {len(reference)} -- re-check --bin-ms/--buffer-ms"
    )

    corr = np.zeros((args.n_layers, args.n_heads))
    for layer in range(args.n_layers):
        for head in range(args.n_heads):
            corr[layer, head] = pearson(excess_disp[layer, head], reference)
    return corr


def train(args):
    split_seed = args.seed if args.split_seed is None else args.split_seed
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and args.device != "cpu" else "cpu")
    print(f"device: {device}")

    acf = np.load(ACF_PATH)
    reference = acf["pattern_25bin"]
    print(f"loaded digitized ACF pattern from {ACF_PATH}, {len(reference)} bins")

    cache_suffix = f"_buf{args.buffer_ms}" if args.buffer_ms else ""
    cache_path = os.path.join(HERE, "..", "cache", f"{args.session}_{args.region}{cache_suffix}.npz")
    d = SessionData.load(cache_path)
    n_classes = d.n_row_classes * d.n_col_classes
    print(f"loaded {cache_path}: {d.spikes.shape}, {d.n_row_classes}x{d.n_col_classes} grid ({n_classes} flat classes), {d.n_neurons} neurons, t0_ms={d.t0_ms}")
    trial_duration_ms = float(d.spikes.shape[-1])

    edges = time_bin_edges(trial_duration_ms=trial_duration_ms, bin_ms=args.bin_ms, start_ms=d.t0_ms)
    centers = bin_centers_of(edges)

    print(f"seed={args.seed} (weight init/batch order)  split_seed={split_seed} (trial split)")
    splits = stratified_trial_split(d.combined_labels(), seed=split_seed, val_frac=args.val_frac, test_frac=args.test_frac)
    print(f"split sizes: train={len(splits.train)} val={len(splits.val)} test={len(splits.test)}")
    corr_eval_idx = splits.test[: args.corr_max_trials] if args.corr_max_trials and args.corr_max_trials > 0 else splits.test
    print(f"per-epoch correlation eval set: {len(corr_eval_idx)} trials, every {args.corr_every} epochs")

    t0 = time.time()
    baseline_acc = run_logreg_baseline(d, splits)
    print(f"[baseline: total-spike-count logistic regression] acc={baseline_acc} ({time.time()-t0:.1f}s)")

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
    epoch_attn_corr = []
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
            batch = collate_tokens(spikes_to_tokens(spikes, t0_ms=d.t0_ms))
            batch = {k: v.to(device) for k, v in batch.items()}

            logits, _ = model(d.session_id, batch)
            loss = F.cross_entropy(logits, labels)
            opt.zero_grad()
            loss.backward()
            opt.step()

        train_metrics = evaluate(model, d, splits.train, args.batch_size, device)
        val_metrics = evaluate(model, d, splits.val, args.batch_size, device)
        history.append({"epoch": epoch, "train": train_metrics, "val": val_metrics})

        if epoch % args.corr_every == 0 or epoch == args.epochs - 1:
            corr = compute_head_layer_correlations(model, d, corr_eval_idx, args, device, edges, centers, reference)
            epoch_attn_corr.append({"epoch": epoch, "val_loss": val_metrics["loss"], "correlation": corr.tolist()})
            print(f"  [epoch {epoch}] attn-vs-ACF-pattern correlation per (layer,head):\n{corr}")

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
                f"train_loc={train_metrics['location_acc']:.3f}  "
                f"val_loss={val_metrics['loss']:.3f} val_loc={val_metrics['location_acc']:.3f}"
            )

        if args.patience > 0 and epochs_since_improve >= args.patience:
            print(f"early stopping at epoch {epoch} (no val_loss improvement for {args.patience} epochs)")
            break

    elapsed = time.time() - t0
    print(f"training took {elapsed:.1f}s for {epoch + 1} epochs (best epoch {best_epoch})")

    model.load_state_dict(best_state)
    test_metrics = evaluate(model, d, splits.test, args.batch_size, device)
    print(f"[model, best-val checkpoint from epoch {best_epoch}] test_loss={test_metrics['loss']:.3f} test_loc={test_metrics['location_acc']:.3f}")

    split_suffix = "" if split_seed == args.seed else f"_split{split_seed}"
    buffer_suffix = f"_buf{args.buffer_ms}" if args.buffer_ms else ""
    run_name = f"{args.session}_{args.region}_seed{args.seed}{split_suffix}{buffer_suffix}_epochcorr"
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
        "trial_duration_ms": trial_duration_ms,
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

    with open(os.path.join(results_dir, f"{run_name}_attn_corr.json"), "w") as f:
        json.dump({"n_layers": args.n_layers, "n_heads": args.n_heads, "rows": epoch_attn_corr}, f, indent=2)

    print(f"saved checkpoint  -> checkpoints/{run_name}.pt")
    print(f"saved summary     -> results/{run_name}.json")
    print(f"saved epoch-corr  -> results/{run_name}_attn_corr.json")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--session", required=True)
    p.add_argument("--region", required=True)
    p.add_argument("--buffer-ms", type=int, default=250,
                    help="windowed-width analysis needs a buffered cache -- defaults to 250 here "
                         "(unlike train.py's default of 0) since this script's whole point requires it.")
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
    p.add_argument("--d-model", type=int, default=32)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--n-layers", type=int, default=2)
    p.add_argument("--bin-ms", type=float, default=10.0)
    p.add_argument("--device", default="auto", choices=["auto", "cpu"])
    p.add_argument("--corr-every", type=int, default=5, help="compute attn-vs-ACF-pattern correlation every N epochs")
    p.add_argument("--corr-max-trials", type=int, default=150,
                    help="cap the per-epoch correlation eval set to this many test trials to control cost "
                         "(0 or negative = use the full test set)")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
