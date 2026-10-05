"""
Heatmap visualization of SpikeTransformer attention weights for a trained
checkpoint (see src/attention.py for the extraction/binning machinery).

Per (checkpoint, session) evaluated on that session's test split, saves under
results/attention/<checkpoint_name>_<session_id>/:
  - token_token_heatmap.png: query-time x key-time attention, averaged over
    all test trials, one subplot per (layer, head)
  - cls_attention_curve.png: CLS token's attention to each time bin, one line
    per head, one subplot per layer -- this is what the classifier actually
    reads
  - lag_attention_curve.png: attention_vs_lag()'s mean-weight-vs-lag curve,
    one line per head per layer, with mean_abs_lag/median_lag/mass_interval_80
    overlaid directly on the curve they summarize
  - attention_width_curve.png: attention_width_per_query()'s per-query-time
    width curve -- one width(query_time) value per query bin per head/layer,
    x-axis stays query time instead of collapsing into lag like the plot
    above -- shows whether attention width depends on when in the trial the
    query falls
  - attention_width_excess_curve.png: attention_width_excess()'s
    width-minus-uniform-null curve -- isolates whatever's left after
    subtracting out the part of attention_width_curve.png that's guaranteed
    by trial-boundary geometry alone, so a flat line at 0 means "no learned
    structure beyond chance at that query time"
  - example_trial_<idx>.png (x --n-example-trials): raw, unbinned attention
    for a few individual test trials, tokens sorted by time (CLS first)
  - attention_summary.npz: the raw binned arrays + attention_vs_lag() metrics,
    for later ACF comparison / further analysis without rerunning inference

Works for both a single-session checkpoint (pass one session id) and a
multi-session checkpoint (pass all its sessions, comma-separated -- each is
evaluated with its own session_id so the correct per-session neuron-identity
embedding table is used, per src/model.py's SessionNeuronEmbedding).

Usage:
    # single-session checkpoint
    python scripts/plot_attention.py --checkpoint checkpoints/763673393_HVA_seed0.pt \\
        --sessions 763673393 --region HVA --seed 0

    # multi-session checkpoint: list every session baked into it
    python scripts/plot_attention.py --checkpoint checkpoints/multisession_HVA_761418226-763673393_seed0.pt \\
        --sessions 761418226,763673393 --region HVA --seed 0
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from data import SessionData
from splits import stratified_trial_split
from model import SpikeTransformer
from attention import (
    AttentionAccumulator,
    attention_vs_lag,
    attention_width_excess,
    attention_width_per_query,
    bin_centers_of,
    extract_attention_batch,
    extract_example_trial,
    time_bin_edges,
)

HERE = os.path.dirname(__file__)
CACHE_DIR = os.path.join(HERE, "..", "cache")


def load_model(checkpoint_path, sessions, n_neurons_by_session, d_model, n_heads, n_layers, device, trial_duration_ms=250.0):
    model = SpikeTransformer(
        d_model=d_model, n_heads=n_heads, n_layers=n_layers,
        dim_feedforward=d_model * 2, n_classes=81, dropout=0.0, trial_duration_ms=trial_duration_ms,
    ).to(device)
    for sid in sessions:
        model.add_session(sid, n_neurons_by_session[sid])
    state = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state)
    model.eval()
    return model


def plot_token_token(mean, bin_centers, title, out_path):
    n_layers, n_heads = mean.shape[:2]
    fig, axes = plt.subplots(n_layers, n_heads, figsize=(3.2 * n_heads, 3.2 * n_layers), squeeze=False)
    vmax = np.nanpercentile(mean, 99) or 1.0
    im = None
    for l in range(n_layers):
        for h in range(n_heads):
            ax = axes[l][h]
            im = ax.imshow(
                mean[l, h], origin="lower", cmap="viridis", vmin=0, vmax=vmax,
                extent=[bin_centers[0], bin_centers[-1], bin_centers[0], bin_centers[-1]],
            )
            ax.set_title(f"layer {l} head {h}", fontsize=9)
            if l == n_layers - 1:
                ax.set_xlabel("key time (ms)")
            if h == 0:
                ax.set_ylabel("query time (ms)")
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.6, label="mean attention weight")
    fig.suptitle(title, fontsize=10)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_cls_curve(cls_mean, bin_centers, title, out_path):
    n_layers, n_heads = cls_mean.shape[:2]
    fig, axes = plt.subplots(n_layers, 1, figsize=(6, 2.5 * n_layers), squeeze=False)
    for l in range(n_layers):
        ax = axes[l][0]
        for h in range(n_heads):
            ax.plot(bin_centers, cls_mean[l, h], label=f"head {h}")
        ax.set_title(f"layer {l}", fontsize=9)
        ax.set_xlabel("token time (ms)")
        ax.set_ylabel("CLS -> token attn")
        ax.legend(fontsize=7)
    fig.suptitle(title, fontsize=10)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_lag_curve(lag_result, title, out_path):
    """attention_vs_lag() output as a curve: mean attention weight vs
    lag = key_time - query_time, one subplot per layer, one line per head.
    Overlays the three summary metrics directly on the curve they're
    computed from: mean_abs_lag in the legend, median_lag as a dashed
    vertical line, mass_interval_80 as a shaded band.
    """
    lag_values = lag_result["lag_values"]
    lag_weight = lag_result["lag_weight"]
    mean_abs_lag = lag_result["mean_abs_lag"]
    median_lag = lag_result["median_lag"]
    mass_interval_80 = lag_result["mass_interval_80"]

    n_layers, n_heads, _ = lag_weight.shape
    colors = plt.cm.tab10.colors
    fig, axes = plt.subplots(n_layers, 1, figsize=(6.5, 2.8 * n_layers), squeeze=False)
    for l in range(n_layers):
        ax = axes[l][0]
        for h in range(n_heads):
            c = colors[h % len(colors)]
            ax.plot(lag_values, lag_weight[l, h], color=c,
                     label=f"head {h}  mean|lag|={mean_abs_lag[l, h]:.0f}ms")
            lo, hi = mass_interval_80[l, h]
            if not np.isnan(lo):
                ax.axvspan(lo, hi, color=c, alpha=0.08)
            if not np.isnan(median_lag[l, h]):
                ax.axvline(median_lag[l, h], color=c, linestyle="--", linewidth=1, alpha=0.6)
        ax.axvline(0, color="k", linewidth=0.8, alpha=0.5)
        ax.set_title(f"layer {l}", fontsize=9)
        ax.set_xlabel("lag = key_time - query_time (ms)")
        ax.set_ylabel("mean attention weight")
        ax.legend(fontsize=7, loc="upper right")
    fig.suptitle(f"{title}\n(shaded = central 80% mass interval, dashed = median_lag)", fontsize=10)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_attention_width_curve(width, bin_centers, title, out_path):
    """attention_width_per_query() output: attention width (ms) as a
    function of query time, one line per head, one subplot per layer.
    Unlike plot_lag_curve, query time stays on the x-axis instead of being
    collapsed away -- shows whether attention behaves differently depending
    on *when in the trial* the query itself falls.

    Always overlays a "uniform-attention null" reference curve (black
    dashed): the same width metric computed as if every key bin got equal
    weight, regardless of learning. This bowl shape is unavoidable near the
    trial edges just from the boundary -- a query at t=5ms simply has almost
    no earlier keys to reach, which pulls its mean |lag| up even with zero
    structure in the attention. A real head's curve only reflects learned
    temporal structure to the extent it deviates from this null.
    """
    n_layers, n_heads, _ = width.shape
    dist = np.abs(bin_centers[None, :] - bin_centers[:, None])
    uniform_null = dist.mean(axis=1)  # same metric under flat/uniform attention

    colors = plt.cm.tab10.colors
    fig, axes = plt.subplots(n_layers, 1, figsize=(6.5, 2.8 * n_layers), squeeze=False)
    for l in range(n_layers):
        ax = axes[l][0]
        ax.plot(bin_centers, uniform_null, color="black", linestyle="--", linewidth=1.3,
                 label="uniform-attention null")
        for h in range(n_heads):
            ax.plot(bin_centers, width[l, h], color=colors[h % len(colors)], marker="o", markersize=2.5, label=f"head {h}")
        ax.set_title(f"layer {l}", fontsize=9)
        ax.set_xlabel("query time (ms)")
        ax.set_ylabel("attention width (ms)\nmean |key_time - query_time|")
        ax.legend(fontsize=7, loc="upper right")
    fig.suptitle(title, fontsize=10)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_attention_width_excess_curve(excess, bin_centers, title, out_path):
    """attention_width_excess() output: real width minus the uniform-attention
    null, per query time, one line per head, one subplot per layer. This is
    what's left of plot_attention_width_curve() after subtracting out the
    part that's guaranteed by trial-boundary geometry alone -- a flat line
    at 0 means "indistinguishable from a model with no learned temporal
    structure at that query time"; below 0 means narrower/more local than
    chance; above 0 means broader/more spread out than chance.
    """
    n_layers, n_heads, _ = excess.shape
    colors = plt.cm.tab10.colors
    fig, axes = plt.subplots(n_layers, 1, figsize=(6.5, 2.8 * n_layers), squeeze=False)
    for l in range(n_layers):
        ax = axes[l][0]
        ax.axhline(0, color="black", linestyle="--", linewidth=1.3, label="uniform-attention null (=0)")
        for h in range(n_heads):
            ax.plot(bin_centers, excess[l, h], color=colors[h % len(colors)], marker="o", markersize=2.5, label=f"head {h}")
        ax.set_title(f"layer {l}", fontsize=9)
        ax.set_xlabel("query time (ms)")
        ax.set_ylabel("excess width (ms)\nreal - uniform null")
        ax.legend(fontsize=7, loc="upper right")
    fig.suptitle(title, fontsize=10)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_example_trial(attn_layers, labels, title, out_path):
    n_layers = len(attn_layers)
    n_heads = attn_layers[0].shape[0]
    n = len(labels)
    fig, axes = plt.subplots(n_layers, n_heads, figsize=(3.2 * n_heads, 3.2 * n_layers), squeeze=False)
    tick_step = max(1, n // 10)
    for l in range(n_layers):
        for h in range(n_heads):
            ax = axes[l][h]
            ax.imshow(attn_layers[l][h], origin="upper", cmap="viridis")
            ax.set_title(f"layer {l} head {h}", fontsize=9)
            ax.set_xticks(range(0, n, tick_step))
            ax.set_xticklabels([labels[i] for i in range(0, n, tick_step)], rotation=90, fontsize=6)
            ax.set_yticks(range(0, n, tick_step))
            ax.set_yticklabels([labels[i] for i in range(0, n, tick_step)], fontsize=6)
    fig.suptitle(title, fontsize=10)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_session(model, session_id, args, device, out_root, ckpt_name):
    cache_suffix = f"_buf{args.buffer_ms}" if args.buffer_ms else ""
    cache_path = os.path.join(CACHE_DIR, f"{session_id}_{args.region}{cache_suffix}.npz")
    d = SessionData.load(cache_path)
    split_seed = args.seed if args.split_seed is None else args.split_seed
    splits = stratified_trial_split(d.combined_labels(), seed=split_seed, val_frac=args.val_frac, test_frac=args.test_frac)
    test_idx = splits.test
    if args.max_trials is not None:
        test_idx = test_idx[: args.max_trials]
    print(f"[{session_id}] evaluating attention on {len(test_idx)} test trials, t0_ms={d.t0_ms}")

    trial_duration_ms = float(d.spikes.shape[-1])
    edges = time_bin_edges(trial_duration_ms=trial_duration_ms, bin_ms=args.bin_ms, start_ms=d.t0_ms)
    centers = bin_centers_of(edges)
    acc = AttentionAccumulator(n_layers=args.n_layers, n_heads=args.n_heads, n_bins=len(centers))

    for i in range(0, len(test_idx), args.batch_size):
        idx = test_idx[i : i + args.batch_size]
        spikes = torch.from_numpy(d.spikes[idx].astype(np.float32))
        attn_maps, tokens = extract_attention_batch(model, session_id, spikes, device, t0_ms=d.t0_ms)
        acc.add_batch(attn_maps, tokens, edges)

    result = acc.finalize()
    session_dir = os.path.join(out_root, f"{ckpt_name}_{session_id}")
    os.makedirs(session_dir, exist_ok=True)

    plot_token_token(
        result["token_token_mean"], centers,
        f"{ckpt_name} / session {session_id} / {args.region}\ntoken-token attention (avg over {result['n_trials']} test trials)",
        os.path.join(session_dir, "token_token_heatmap.png"),
    )
    plot_cls_curve(
        result["cls_mean"], centers,
        f"{ckpt_name} / session {session_id} / {args.region}\nCLS->token attention vs time",
        os.path.join(session_dir, "cls_attention_curve.png"),
    )

    lag = attention_vs_lag(result["token_token_mean"], centers)
    plot_lag_curve(
        lag,
        f"{ckpt_name} / session {session_id} / {args.region}",
        os.path.join(session_dir, "lag_attention_curve.png"),
    )
    width = attention_width_per_query(result["token_token_mean"], centers)
    plot_attention_width_curve(
        width, centers,
        f"{ckpt_name} / session {session_id} / {args.region}",
        os.path.join(session_dir, "attention_width_curve.png"),
    )
    excess = attention_width_excess(width, centers)
    plot_attention_width_excess_curve(
        excess, centers,
        f"{ckpt_name} / session {session_id} / {args.region}",
        os.path.join(session_dir, "attention_width_excess_curve.png"),
    )
    np.savez(
        os.path.join(session_dir, "attention_summary.npz"),
        token_token_mean=result["token_token_mean"], cls_mean=result["cls_mean"],
        bin_centers=centers, n_trials=result["n_trials"],
        attention_width_per_query=width, attention_width_excess=excess, **lag,
    )
    print(f"  mean_abs_lag per (layer,head) [ms]:\n{lag['mean_abs_lag']}")

    for k in range(min(args.n_example_trials, len(test_idx))):
        trial_idx = int(test_idx[k])
        ex = extract_example_trial(model, session_id, d, trial_idx, device)
        plot_example_trial(
            ex["attn_layers"], ex["labels"],
            f"{ckpt_name} / session {session_id} / trial {trial_idx}",
            os.path.join(session_dir, f"example_trial_{trial_idx}.png"),
        )

    print(f"  saved plots -> {session_dir}")


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() and args.device != "cpu" else "cpu")
    print(f"device: {device}")
    sessions = args.sessions.split(",")

    cache_suffix = f"_buf{args.buffer_ms}" if args.buffer_ms else ""
    n_neurons_by_session = {}
    trial_duration_ms = None
    for sid in sessions:
        cache_path = os.path.join(CACHE_DIR, f"{sid}_{args.region}{cache_suffix}.npz")
        sd = SessionData.load(cache_path)
        n_neurons_by_session[sid] = sd.n_neurons
        trial_duration_ms = float(sd.spikes.shape[-1])  # must match the checkpoint's training-time value -- see scripts/train.py

    model = load_model(
        args.checkpoint, sessions, n_neurons_by_session,
        args.d_model, args.n_heads, args.n_layers, device, trial_duration_ms=trial_duration_ms,
    )
    ckpt_name = os.path.splitext(os.path.basename(args.checkpoint))[0]
    out_root = os.path.join(HERE, "..", "results", "attention")
    os.makedirs(out_root, exist_ok=True)

    for sid in sessions:
        run_session(model, sid, args, device, out_root, ckpt_name)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--sessions", required=True, help="comma-separated session ids baked into this checkpoint")
    p.add_argument("--region", required=True)
    p.add_argument("--buffer-ms", type=int, default=0,
                    help="must match the --buffer-ms the checkpoint was trained with (see scripts/train.py, "
                         "scripts/preprocess.py) -- loads cache/{session}_{region}_buf{N}.npz instead of "
                         "the plain trial-only cache. 0 (default) reproduces the original behavior exactly.")
    p.add_argument("--seed", type=int, default=0, help="must match the --seed used to train the checkpoint (weight init)")
    p.add_argument("--split-seed", type=int, default=None,
                    help="must match the --split-seed used to train the checkpoint (splits are split-seed-derived); "
                         "defaults to --seed if unset, matching train.py's convention.")
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--test-frac", type=float, default=0.15)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--bin-ms", type=float, default=10.0, help="time-bin width for the aggregated heatmap")
    p.add_argument("--n-example-trials", type=int, default=3, help="how many raw single-trial heatmaps to save")
    p.add_argument("--max-trials", type=int, default=None, help="cap test trials used for the aggregate heatmap (smoke-test use)")
    p.add_argument("--d-model", type=int, default=32)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--n-layers", type=int, default=2)
    p.add_argument("--device", default="auto", choices=["auto", "cpu"])
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
