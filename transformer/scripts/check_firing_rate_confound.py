"""
Firing-rate / spike-density confound check for the attention-vs-lag analysis
(see conversation record: does the "temporal attention band" found by
src/attention.py's attention_width_excess() just track population firing
rate, since more key tokens available at time t can pull in more total
attention mass even with zero learned temporal preference?).

Three quantities, computed per (layer, head) at the same 10ms binning as the
rest of the attention analysis:

  - PSTH(t): population peri-stimulus time histogram -- raw spike count in
    time bin t, summed over every neuron and every evaluated (test-split)
    trial. Computed directly from the cached spike array; no model needed.
  - M(t) = sum_q sum_{k: t_k in bin t} A_qk: total raw attention MASS landing
    on key tokens in bin t, summed over every query token (any time) and
    every evaluated trial. Reconstructed from AttentionAccumulator's
    token_token_sum (= token_token_mean * token_token_count, both already
    computed by finalize() -- only the mean was ever saved to
    attention_summary.npz, so this re-runs inference to get both), marginalized
    over the query-time axis.
  - Abar(t) = M(t) / #{key tokens in bin t} = M(t) / PSTH(t): attention mass
    per available key -- if a "band" in M(t) is really just PSTH(t) showing
    through, Abar(t) should flatten out; if the band survives in Abar(t),
    that's real evidence of a learned temporal preference rather than a
    density artifact.

Sanity check printed per session: sum_t M(t) should be close to sum_t PSTH(t)
(every real query token distributes ~1.0 units of softmax mass across real
keys, and in this self-attention setup the query set IS the key set, so
total mass summed over all queries should be close to the total token count
-- a large mismatch would mean the M(t) reconstruction is wrong).

Usage:
    python scripts/check_firing_rate_confound.py                  # all 16 single-session HVA checkpoints
    python scripts/check_firing_rate_confound.py --session 763673393 --region HVA
"""
import argparse
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from data import SessionData  # noqa: E402
from splits import stratified_trial_split  # noqa: E402
from attention import AttentionAccumulator, extract_attention_batch, time_bin_edges, bin_centers_of  # noqa: E402

sys.path.insert(0, HERE)
from plot_attention import load_model  # noqa: E402

CACHE_DIR = os.path.join(HERE, "..", "cache")
CKPT_DIR = os.path.join(HERE, "..", "checkpoints")
OUT_DIR = os.path.join(HERE, "..", "results", "attention")


def psth_counts(d: SessionData, test_idx: np.ndarray, edges: np.ndarray) -> np.ndarray:
    spikes = d.spikes[test_idx]  # (n_test, n_neurons, n_time) int8
    per_ms = spikes.sum(axis=(0, 1)).astype(np.float64)  # (n_time,)
    n_time = per_ms.shape[0]
    bin_ms = edges[1] - edges[0]
    n_bins = len(edges) - 1
    assert abs(bin_ms - round(bin_ms)) < 1e-9 and n_time == n_bins * int(round(bin_ms)), (
        f"n_time={n_time} must be an exact multiple of bin_ms={bin_ms} for this reshape-based binning"
    )
    return per_ms.reshape(n_bins, int(round(bin_ms))).sum(axis=1)  # (n_bins,)


def process_session(session_id, region, seed, split_seed, d_model, n_heads, n_layers, bin_ms, batch_size, device):
    cache_path = os.path.join(CACHE_DIR, f"{session_id}_{region}.npz")
    d = SessionData.load(cache_path)
    splits = stratified_trial_split(d.combined_labels(), seed=split_seed, val_frac=0.15, test_frac=0.15)
    test_idx = splits.test

    ckpt_path = os.path.join(CKPT_DIR, f"{session_id}_{region}_seed{seed}.pt")
    model = load_model(ckpt_path, [session_id], {session_id: d.n_neurons}, d_model, n_heads, n_layers, device)

    edges = time_bin_edges(trial_duration_ms=250.0, bin_ms=bin_ms)
    centers = bin_centers_of(edges)
    acc = AttentionAccumulator(n_layers=n_layers, n_heads=n_heads, n_bins=len(centers))
    for i in range(0, len(test_idx), batch_size):
        idx = test_idx[i : i + batch_size]
        spikes = torch.from_numpy(d.spikes[idx].astype(np.float32))
        attn_maps, tokens = extract_attention_batch(model, session_id, spikes, device)
        acc.add_batch(attn_maps, tokens, edges)
    result = acc.finalize()

    mean = result["token_token_mean"]   # (n_layers, n_heads, n_bins, n_bins) [query_bin, key_bin]
    count = result["token_token_count"]
    raw_sum = np.where(count > 0, mean * count, 0.0)
    M = raw_sum.sum(axis=2)  # marginalize over query_bin -> (n_layers, n_heads, n_bins) indexed by key_bin

    psth = psth_counts(d, test_idx, edges)  # (n_bins,)
    with np.errstate(invalid="ignore", divide="ignore"):
        Abar = np.where(psth[None, None, :] > 0, M / psth[None, None, :], np.nan)

    corr = np.full((n_layers, n_heads), np.nan)
    valid = psth > 0
    for l in range(n_layers):
        for h in range(n_heads):
            if valid.sum() > 2 and np.std(M[l, h, valid]) > 0:
                corr[l, h] = np.corrcoef(M[l, h, valid], psth[valid])[0, 1]

    total_M = M.sum(axis=2)  # (n_layers, n_heads) -- should be close to psth.sum() per the docstring's invariant
    print(
        f"[{session_id}] test_trials={len(test_idx)} psth.sum()={psth.sum():.0f} "
        f"total_M range=[{total_M.min():.0f}, {total_M.max():.0f}] "
        f"(should be close to psth.sum() if M(t) reconstruction is correct)"
    )
    print(f"[{session_id}] corr(M, PSTH) per (layer,head):\n{corr}")

    return {
        "bin_centers": centers, "psth": psth, "M": M, "Abar": Abar, "corr_M_psth": corr,
        "total_M": total_M, "n_test_trials": len(test_idx),
    }


def discover_sessions(region):
    ckpts = sorted(glob.glob(os.path.join(CKPT_DIR, f"*_{region}_seed0.pt")))
    sessions = []
    for p in ckpts:
        name = os.path.splitext(os.path.basename(p))[0]  # "{session}_{region}_seed0"
        if name.startswith("multisession"):
            continue
        sid = name[: -len(f"_{region}_seed0")]
        sessions.append(sid)
    return sessions


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() and args.device != "cpu" else "cpu")
    sessions = [args.session] if args.session else discover_sessions(args.region)
    print(f"{len(sessions)} sessions: {sessions}")

    per_session = {}
    for sid in sessions:
        per_session[sid] = process_session(
            sid, args.region, args.seed, args.seed, args.d_model, args.n_heads, args.n_layers,
            args.bin_ms, args.batch_size, device,
        )

    centers = per_session[sessions[0]]["bin_centers"]
    n_layers, n_heads = per_session[sessions[0]]["M"].shape[:2]
    os.makedirs(OUT_DIR, exist_ok=True)
    np.savez(
        os.path.join(OUT_DIR, f"firing_rate_confound_seed{args.seed}_n{len(sessions)}.npz"),
        sessions=np.array(sessions), bin_centers=centers,
        **{f"{sid}_psth": per_session[sid]["psth"] for sid in sessions},
        **{f"{sid}_M": per_session[sid]["M"] for sid in sessions},
        **{f"{sid}_Abar": per_session[sid]["Abar"] for sid in sessions},
        **{f"{sid}_corr": per_session[sid]["corr_M_psth"] for sid in sessions},
    )

    # cross-session aggregate: normalize each session's PSTH and head-averaged M to unit sum
    # before averaging, so sessions with different trial counts / neuron counts are comparable in shape.
    fig, axes = plt.subplots(n_layers, 2, figsize=(13, 4.4 * n_layers), squeeze=False)
    all_corrs = {l: [] for l in range(n_layers)}
    for layer in range(n_layers):
        psth_norm, M_norm, Abar_stack = [], [], []
        for sid in sessions:
            psth = per_session[sid]["psth"]
            M_head_avg = per_session[sid]["M"][layer].mean(axis=0)  # avg over heads -> (n_bins,)
            Abar_head_avg = np.nanmean(per_session[sid]["Abar"][layer], axis=0)  # (n_bins,)
            psth_norm.append(psth / psth.sum())
            M_norm.append(M_head_avg / M_head_avg.sum())
            Abar_stack.append(Abar_head_avg / np.nanmean(Abar_head_avg))  # normalize to mean=1, keep sign of deviation
            all_corrs[layer].extend(per_session[sid]["corr_M_psth"][layer].tolist())

        psth_norm = np.stack(psth_norm); M_norm = np.stack(M_norm); Abar_stack = np.stack(Abar_stack)
        mean_corr = np.nanmean(all_corrs[layer])

        ax = axes[layer][0]
        for arr, label, color in [(psth_norm, "PSTH(t)  [spike density]", "#5c6a7e"), (M_norm, "M(t)  [raw attention mass]", "#b5504a")]:
            m = arr.mean(axis=0); sem = arr.std(axis=0, ddof=1) / np.sqrt(arr.shape[0])
            ax.plot(centers, m, label=label, color=color, marker="o", ms=3)
            ax.fill_between(centers, m - sem, m + sem, alpha=0.2, color=color)
        ax.set_title(f"layer {layer}: PSTH vs raw attention mass (both unit-sum-normalized)\nmean corr(M,PSTH) across heads/sessions = {mean_corr:.3f}")
        ax.set_xlabel("time (ms)"); ax.set_ylabel("normalized"); ax.legend(fontsize=8)

        ax2 = axes[layer][1]
        m2 = np.nanmean(Abar_stack, axis=0); sem2 = np.nanstd(Abar_stack, axis=0, ddof=1) / np.sqrt(Abar_stack.shape[0])
        ax2.axhline(1.0, color="black", ls="--", lw=1, label="flat (=no density-independent structure)")
        ax2.plot(centers, m2, color="#2c7a63", marker="o", ms=3, label="Abar(t) = M(t)/PSTH(t), normalized to mean 1")
        ax2.fill_between(centers, m2 - sem2, m2 + sem2, alpha=0.2, color="#2c7a63")
        ax2.set_title(f"layer {layer}: attention per available key (density-normalized)")
        ax2.set_xlabel("time (ms)"); ax2.set_ylabel("Abar(t), relative to session mean"); ax2.legend(fontsize=8)

    fig.suptitle(f"Firing-rate confound check: PSTH vs. attention mass, n={len(sessions)} sessions, seed={args.seed}", y=1.02)
    fig.tight_layout()
    out_png = os.path.join(OUT_DIR, f"firing_rate_confound_seed{args.seed}_n{len(sessions)}.png")
    fig.savefig(out_png, dpi=130, bbox_inches="tight")
    print(f"saved {out_png}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--session", default=None, help="single session id; default: all sessions with a *_{region}_seed{seed}.pt checkpoint")
    p.add_argument("--region", default="HVA")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--bin-ms", type=float, default=10.0)
    p.add_argument("--d-model", type=int, default=32)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--n-layers", type=int, default=2)
    p.add_argument("--device", default="auto", choices=["auto", "cpu"])
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
