"""
Head-ablation study: for one session's trained SpikeTransformer checkpoint,
measure how much test accuracy drops when each individual attention head is
"turned off" -- see conversation record: "distinguish the head that
generates the most similar temporal scale structure ... off it ... see how
the accuracy is changing."

No retraining: an already-trained checkpoint is loaded, then for each
(layer, head) the head's contribution is zeroed and test accuracy is
re-measured, then restored before moving to the next head. "Zeroing a
head" = zeroing the columns of that layer's nn.MultiheadAttention.out_proj
weight that correspond to that head's slice of the concatenated per-head
output (out_proj is applied to the heads concatenated in head-major order,
so head h occupies columns [h*head_dim : (h+1)*head_dim]) -- this makes
that head's output contribute exactly zero to the residual stream,
regardless of what it attended to. Verified empirically (see conversation
record) against an independent method (zeroing the head's V-projection
instead) that gives bit-identical output -- confirms the column mapping is
correct, not just plausible.

Usage:
    python scripts/ablate_heads.py --session 763673393 --region HVA --buffer-ms 250 --seed 0
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from data import SessionData
from splits import stratified_trial_split
from model import SpikeTransformer, spikes_to_tokens, collate_tokens

HERE = os.path.dirname(__file__)


@torch.no_grad()
def evaluate_acc(model, session_id, d: SessionData, indices: np.ndarray, batch_size: int, device) -> float:
    model.eval()
    combined_labels = d.combined_labels()
    all_pred = []
    for i in range(0, len(indices), batch_size):
        idx = indices[i : i + batch_size]
        spikes = torch.from_numpy(d.spikes[idx].astype(np.float32)).to(device)
        batch = collate_tokens(spikes_to_tokens(spikes, t0_ms=d.t0_ms))
        batch = {k: v.to(device) for k, v in batch.items()}
        logits, _ = model(session_id, batch)
        all_pred.append(logits.argmax(-1).cpu().numpy())
    pred = np.concatenate(all_pred)
    return float((pred == combined_labels[indices]).mean())


def main(args):
    device = torch.device("cpu")
    cache_suffix = f"_buf{args.buffer_ms}" if args.buffer_ms else ""
    cache_path = os.path.join(HERE, "..", "cache", f"{args.session}_{args.region}{cache_suffix}.npz")
    d = SessionData.load(cache_path)
    n_classes = d.n_row_classes * d.n_col_classes
    trial_duration_ms = float(d.spikes.shape[-1])

    split_seed = args.seed if args.split_seed is None else args.split_seed
    splits = stratified_trial_split(d.combined_labels(), seed=split_seed, val_frac=args.val_frac, test_frac=args.test_frac)
    print(f"loaded {cache_path}: {d.spikes.shape}, test_n={len(splits.test)}")

    model = SpikeTransformer(
        d_model=args.d_model, n_heads=args.n_heads, n_layers=args.n_layers,
        dim_feedforward=args.d_model * 2, n_classes=n_classes, dropout=0.0,
        trial_duration_ms=trial_duration_ms,
    ).to(device)
    model.add_session(d.session_id, d.n_neurons)
    ckpt_path = os.path.join(HERE, "..", "checkpoints", f"{args.session}_{args.region}_seed{args.seed}{cache_suffix}.pt")
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()

    baseline_acc = evaluate_acc(model, d.session_id, d, splits.test, args.batch_size, device)
    print(f"baseline (no ablation) test acc: {baseline_acc:.4f}")

    head_dim = args.d_model // args.n_heads
    results = {"session": args.session, "region": args.region, "baseline_acc": baseline_acc, "ablations": []}

    for layer in range(args.n_layers):
        out_proj = model.layers[layer].out_proj
        for head in range(args.n_heads):
            col_slice = slice(head * head_dim, (head + 1) * head_dim)
            saved = out_proj.weight[:, col_slice].clone()
            with torch.no_grad():
                out_proj.weight[:, col_slice] = 0
            acc = evaluate_acc(model, d.session_id, d, splits.test, args.batch_size, device)
            with torch.no_grad():
                out_proj.weight[:, col_slice] = saved  # restore before next ablation

            drop = baseline_acc - acc
            results["ablations"].append({
                "layer": layer, "head": head, "ablated_acc": acc,
                "acc_drop": drop, "acc_drop_pct_of_baseline": drop / baseline_acc if baseline_acc > 0 else float("nan"),
            })
            print(f"  layer {layer} head {head}: ablated_acc={acc:.4f}  drop={drop:+.4f}")

    out_dir = os.path.join(HERE, "..", "results", "ablation")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{args.session}_{args.region}_head_ablation.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"saved -> {out_path}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--session", required=True)
    p.add_argument("--region", required=True)
    p.add_argument("--buffer-ms", type=int, default=250)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--split-seed", type=int, default=None)
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--test-frac", type=float, default=0.15)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--d-model", type=int, default=32)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--n-layers", type=int, default=2)
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
