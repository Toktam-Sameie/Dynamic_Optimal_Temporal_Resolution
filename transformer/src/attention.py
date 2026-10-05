"""
Attention extraction and time-binning for a trained SpikeTransformer.

This is step 2 of the primary scientific analysis in discription.txt
("extract attention matrices for every layer and head") and the first half
of step 3 ("convert attention into an attention-versus-temporal-lag
distribution") -- see src/model.py's docstring: model.forward() already
returns raw per-layer attention weights for exactly this purpose, so no
hook-based extraction is needed.

Two views are produced, both from the same raw (B, n_heads, L, L) attention
tensors model.forward() returns:

  1. Time-binned, trial-averaged token-to-token attention (AttentionAccumulator):
     each token's continuous spike time is binned into `bin_ms`-wide bins, and
     attention weight is averaged over all query/key token pairs (across all
     accumulated trials) that land in each (query_bin, key_bin) cell. Raw
     per-trial (B, n_heads, L, L) tensors are only ever held for one batch at
     a time (summed into running float64 accumulators immediately) -- HVA-scale
     sessions OOM interactive Bash well below the node's real capacity even
     just for training, see the sandbox-memory-limit project note, so this
     avoids holding hundreds of trials' full attention tensors in memory.
  2. Raw, unbinned, single-trial attention (extract_example_trial): tokens
     sorted by time (CLS first) for a qualitative look at individual trials,
     where each row/column is one real spike event rather than a time bin.

attention_vs_lag() then collapses the (query_bin, key_bin) heatmap into a
1D distribution over lag = key_time - query_time, plus the summary metrics
discription.txt asks for (weighted mean |lag|, median lag, 80% mass
interval). The ACF-timescale comparison (step 5) and the required controls
(shuffled labels, random-init model, temporally shuffled data, etc.) are not
implemented here -- this module only covers "does the model attend to
anything sensible," step 5+ needs those control models trained separately.
"""
import os
import sys
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))
from model import spikes_to_tokens, collate_tokens  # noqa: E402


@torch.no_grad()
def extract_attention_batch(model, session_id: str, spikes: torch.Tensor, device, t0_ms: float = 0.0):
    """Run one batch of trials through `model` and return raw attention.

    spikes: (B, n_neurons, n_time) float/int tensor, NOT yet moved to device.
    t0_ms: pass SessionData.t0_ms -- see src/model.py's spikes_to_tokens().
    Returns (attn_maps, tokens):
      attn_maps: list (len n_layers) of (B, n_heads, L, L) tensors, on device.
      tokens: the collate_tokens() dict (neuron_idx, time_ms, is_cls,
              pad_mask), on device -- time_ms/is_cls/pad_mask are what the
              binning functions below need to interpret attn_maps.
    """
    model.eval()
    spikes = spikes.to(device)
    tokens = collate_tokens(spikes_to_tokens(spikes, t0_ms=t0_ms))
    tokens = {k: v.to(device) for k, v in tokens.items()}
    _, attn_maps = model(session_id, tokens)
    return attn_maps, tokens


@torch.no_grad()
def extract_attention_logits_batch(model, session_id: str, spikes: torch.Tensor, device, t0_ms: float = 0.0):
    """Like extract_attention_batch(), but additionally returns the raw
    PRE-softmax scaled dot-product scores (QK^T / sqrt(head_dim)) per layer
    -- what each nn.MultiheadAttention computes internally right before
    softmax, which the module itself never exposes (need_weights=True only
    ever returns the post-softmax weights, see src/model.py's forward()).

    Manually replicates SpikeTransformer.forward()'s embedding + per-layer
    attention/norm/FFN stack using the model's own learned in_proj_weight /
    in_proj_bias / out_proj, so this is read off the EXISTING trained
    weights -- no retraining, no architecture change to the model that was
    actually trained. Downstream hidden states use the real (masked)
    softmax weights, same as model.forward() -- only the extra logit tensor
    is new, so layer 2+ sees exactly the trajectory it saw during training.

    See conversation record: motivated by whether comparing attention
    across different keys is more informative from the raw, signed,
    un-normalized query-key compatibility score than from the post-softmax
    weight, which is forced into a simplex (sum to 1 per query) and so is
    never independent of what else was in that row.

    Returns (logit_maps, attn_maps, tokens):
      logit_maps: list (len n_layers) of (B, n_heads, L, L) raw scores, on
                  device. UNMASKED -- padded-key columns still hold a real
                  dot product rather than -inf -- safe because every caller
                  (AttentionAccumulator etc.) slices down to real
                  (non-pad, non-CLS) rows/cols before use, same convention
                  already used for attn_maps.
      attn_maps: list of (B, n_heads, L, L) post-softmax weights, should be
                 numerically identical to model.forward()'s own output for
                 the same input (verified in
                 scripts/extract_attention_logits.py's startup self-check).
      tokens: the same collate_tokens() dict extract_attention_batch()
              returns.
    """
    model.eval()
    spikes = spikes.to(device)
    tokens = collate_tokens(spikes_to_tokens(spikes, t0_ms=t0_ms))
    tokens = {k: v.to(device) for k, v in tokens.items()}

    neuron_idx = tokens["neuron_idx"]
    time_ms = tokens["time_ms"]
    is_cls = tokens["is_cls"]
    pad_mask = tokens["pad_mask"]
    batch, seq_len = neuron_idx.shape

    neuron_part = model.neuron_embed(session_id, neuron_idx)
    time_part = model.time_embed(time_ms)
    x = neuron_part + time_part
    cls = model.cls_token.expand(batch, 1, model.d_model)
    x = torch.where(is_cls.unsqueeze(-1), cls.expand(-1, seq_len, -1), x)
    x = model.dropout(x)

    logit_maps, attn_maps = [], []
    for attn, norm1, norm2, ffn in zip(model.layers, model.norms1, model.norms2, model.ffns):
        n_heads, head_dim = attn.num_heads, attn.head_dim
        qkv = F.linear(x, attn.in_proj_weight, attn.in_proj_bias)
        q, k, v = qkv.chunk(3, dim=-1)
        q, k, v = (t.view(batch, seq_len, n_heads, head_dim).transpose(1, 2) for t in (q, k, v))
        scores = torch.matmul(q, k.transpose(-2, -1)) / (head_dim ** 0.5)  # (B,H,L,L), pre-softmax
        masked_scores = scores.masked_fill(pad_mask[:, None, None, :], float("-inf"))
        weights = torch.softmax(masked_scores, dim=-1)
        attn_out = torch.matmul(weights, v)  # (B,H,L,Dh)
        attn_out = attn_out.transpose(1, 2).reshape(batch, seq_len, attn.embed_dim)
        attn_out = F.linear(attn_out, attn.out_proj.weight, attn.out_proj.bias)

        x = norm1(x + attn_out)
        x = norm2(x + ffn(x))
        logit_maps.append(scores)
        attn_maps.append(weights)

    return logit_maps, attn_maps, tokens


def time_bin_edges(trial_duration_ms: float = 250.0, bin_ms: float = 10.0, start_ms: float = 0.0) -> np.ndarray:
    """start_ms: time of the first edge -- 0.0 for the standard trial-only
    range; pass SessionData.t0_ms (negative) for a buffered session so bins
    span the full [t0_ms, t0_ms+trial_duration_ms) range (see conversation
    record's edge-effect fix and src/data.py's SessionData.t0_ms docstring)."""
    n_bins = int(np.ceil(trial_duration_ms / bin_ms))
    return start_ms + np.arange(n_bins + 1) * bin_ms


def bin_centers_of(edges: np.ndarray) -> np.ndarray:
    return (edges[:-1] + edges[1:]) / 2.0


def _bin_of(time_ms: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Right-open bin index [edges[i], edges[i+1)) for each time, clipped to range."""
    idx = np.searchsorted(edges, time_ms, side="right") - 1
    return np.clip(idx, 0, len(edges) - 2)


class AttentionAccumulator:
    """Streaming (query_bin, key_bin) attention average across many trials.

    Two things are accumulated separately:
      - token_token: attention among real spike tokens only (CLS and padding
        excluded from both query and key axes) -- this is the object the
        attention-vs-lag analysis (attention_vs_lag below) operates on.
      - cls: the CLS token's attention row (query=CLS, key=each real token's
        time bin) -- this is what the classification head actually reads,
        see src/model.py's docstring on the CLS attention row.
    """

    def __init__(self, n_layers: int, n_heads: int, n_bins: int):
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.n_bins = n_bins
        self.token_token_sum = np.zeros((n_layers, n_heads, n_bins, n_bins), dtype=np.float64)
        self.token_token_count = np.zeros((n_layers, n_heads, n_bins, n_bins), dtype=np.float64)
        self.cls_sum = np.zeros((n_layers, n_heads, n_bins), dtype=np.float64)
        self.cls_count = np.zeros((n_layers, n_heads, n_bins), dtype=np.float64)
        self.n_trials = 0

    def add_batch(self, attn_maps: List[torch.Tensor], tokens: Dict[str, torch.Tensor], edges: np.ndarray):
        time_ms = tokens["time_ms"].detach().cpu().numpy()
        is_cls = tokens["is_cls"].detach().cpu().numpy()
        pad_mask = tokens["pad_mask"].detach().cpu().numpy()
        real = (~pad_mask) & (~is_cls)  # real spike-token positions

        batch = time_ms.shape[0]
        for b in range(batch):
            r = real[b]
            self.n_trials += 1
            if not r.any():
                continue
            bins = _bin_of(time_ms[b][r], edges)
            cls_pos = 0  # collate_tokens always puts CLS at position 0

            for layer_idx, attn in enumerate(attn_maps):
                a = attn[b].detach().cpu().numpy()  # (n_heads, L, L)
                sub = a[:, r][:, :, r]  # (n_heads, n_real, n_real) -- real tokens only
                cls_row = a[:, cls_pos, :][:, r]  # (n_heads, n_real) -- CLS attending to real tokens
                for h in range(self.n_heads):
                    np.add.at(self.token_token_sum[layer_idx, h], (bins[:, None], bins[None, :]), sub[h])
                    np.add.at(self.token_token_count[layer_idx, h], (bins[:, None], bins[None, :]), 1.0)
                    np.add.at(self.cls_sum[layer_idx, h], bins, cls_row[h])
                    np.add.at(self.cls_count[layer_idx, h], bins, 1.0)

    def finalize(self) -> Dict[str, np.ndarray]:
        with np.errstate(invalid="ignore", divide="ignore"):
            token_token_mean = np.where(self.token_token_count > 0, self.token_token_sum / self.token_token_count, np.nan)
            cls_mean = np.where(self.cls_count > 0, self.cls_sum / self.cls_count, np.nan)
        return {
            "token_token_mean": token_token_mean,   # (n_layers, n_heads, n_bins, n_bins)
            "cls_mean": cls_mean,                    # (n_layers, n_heads, n_bins)
            "token_token_count": self.token_token_count,
            "cls_count": self.cls_count,
            "n_trials": self.n_trials,
        }


@torch.no_grad()
def extract_example_trial(model, session_id: str, session_data, trial_idx: int, device) -> Dict:
    """Raw, unbinned attention for one trial, tokens sorted by time (CLS first).

    Returns {"attn_layers": list of (n_heads, n, n) arrays, "labels": list of
    str, len n} for a qualitative single-trial heatmap.
    """
    spikes = torch.from_numpy(session_data.spikes[trial_idx : trial_idx + 1].astype(np.float32))
    attn_maps, tokens = extract_attention_batch(model, session_id, spikes, device, t0_ms=getattr(session_data, "t0_ms", 0.0))

    time_ms = tokens["time_ms"][0].detach().cpu().numpy()
    is_cls = tokens["is_cls"][0].detach().cpu().numpy()
    pad_mask = tokens["pad_mask"][0].detach().cpu().numpy()
    valid = ~pad_mask

    cls_idx = np.where(valid & is_cls)[0]
    real_idx = np.where(valid & ~is_cls)[0]
    real_idx = real_idx[np.argsort(time_ms[real_idx])]
    order = np.concatenate([cls_idx, real_idx])
    labels = ["CLS"] + [f"{time_ms[i]:.0f}" for i in real_idx]

    attn_layers = []
    for attn in attn_maps:
        full = attn[0].detach().cpu().numpy()  # (n_heads, L, L)
        attn_layers.append(full[:, order][:, :, order])  # (n_heads, n, n)
    return {"attn_layers": attn_layers, "labels": labels}


def attention_width_per_query(token_token_mean: np.ndarray, bin_centers: np.ndarray) -> np.ndarray:
    """Per-query-time attention width: for each query time bin, the
    attention-weighted mean |key_time - query_time| using only that query's
    own row of the (already trial-averaged) token_token_mean heatmap --
    "how far in time does a query at this moment typically reach," as a
    function of when in the trial the query itself falls.

    Unlike attention_vs_lag() (which collapses over every query bin into one
    curve over lag, losing query-time information entirely), this keeps
    query time as the x-axis: one width(query_time) curve per (layer, head).
    Trial-averaging already happened in AttentionAccumulator.finalize() --
    token_token_mean's cells are means over every real token pair, across
    every accumulated trial, that landed in that (query_bin, key_bin) cell --
    so nothing here needs to re-touch individual trials.

    Returns: (n_layers, n_heads, n_bins) array, ms. nan where a query bin had
    no attention mass at all (e.g. no real tokens landed in it).
    """
    n_layers, n_heads, n_bins, _ = token_token_mean.shape
    dist = np.abs(bin_centers[None, :] - bin_centers[:, None])  # (n_bins_query, n_bins_key)
    width = np.full((n_layers, n_heads, n_bins), np.nan)
    for l in range(n_layers):
        for h in range(n_heads):
            w = np.nan_to_num(token_token_mean[l, h], nan=0.0)
            w = np.clip(w, 0, None)  # attention weights are non-negative; guard fp noise
            row_sum = w.sum(axis=1)  # (n_bins_query,)
            valid = row_sum > 0
            width[l, h, valid] = (w[valid] * dist[valid]).sum(axis=1) / row_sum[valid]
    return width


def attention_width_excess(width: np.ndarray, bin_centers: np.ndarray) -> np.ndarray:
    """width (real, from attention_width_per_query()) minus the
    uniform-attention null -- what the same width metric would be if every
    key bin got equal weight, i.e. zero learned structure. The null is pure
    trial-boundary geometry (queries near the edges have fewer nearby keys
    to reach), so it's identical for every (layer, head) -- only depends on
    bin_centers. Subtracting it out leaves whatever the model actually did
    beyond that geometric floor: 0 = indistinguishable from no learning at
    that query time; negative = narrower/more local than chance; positive =
    broader/more spread out than chance.

    Returns: (n_layers, n_heads, n_bins) array, ms.
    """
    dist = np.abs(bin_centers[None, :] - bin_centers[:, None])
    uniform_null = dist.mean(axis=1)  # (n_bins,)
    return width - uniform_null[None, None, :]


def attention_width_windowed_per_query(
    token_token_mean: np.ndarray, bin_centers: np.ndarray, window_radius_ms: float = 125.0
) -> np.ndarray:
    """Windowed variant of attention_width_per_query(): same attention-
    weighted mean |key_time - query_time| metric, but each query only looks
    at keys within a fixed symmetric window of +/-window_radius_ms (default
    125ms, i.e. a 250ms total window) instead of the query's entire row
    across the full binned domain. Attention weight within the window is
    renormalized to sum to 1 before taking the weighted mean, so this
    measures "how spread out is attention *within a local 250ms neighborhood
    of the query*," not "how far does attention reach across the whole
    trial."

    This is why a buffered (t0_ms < 0) token_token_mean/bin_centers is
    required to get an unbiased value at the trial's own edges: a query at
    query_time=0 needs real key data from -125ms to +125ms to fill its
    window symmetrically, which only exists in a buffered extraction
    (buf250 gives -250 to +500ms of margin, more than enough) -- an
    unbuffered [0, 250) extraction would silently truncate that query's
    window to keys >= 0 only, one-sided instead of symmetric.

    Returns: (n_layers, n_heads, n_bins) array, ms. nan where a query bin's
    window contains no attention mass (e.g. no real tokens fell inside the
    window for that query, or the query bin itself is empty).
    """
    n_layers, n_heads, n_bins, _ = token_token_mean.shape
    dist = np.abs(bin_centers[None, :] - bin_centers[:, None])  # (n_bins_query, n_bins_key)
    in_window = dist <= window_radius_ms
    width = np.full((n_layers, n_heads, n_bins), np.nan)
    for l in range(n_layers):
        for h in range(n_heads):
            w = np.nan_to_num(token_token_mean[l, h], nan=0.0)
            w = np.clip(w, 0, None)  # attention weights are non-negative; guard fp noise
            w = np.where(in_window, w, 0.0)
            row_sum = w.sum(axis=1)  # (n_bins_query,)
            valid = row_sum > 0
            width[l, h, valid] = (w[valid] * dist[valid]).sum(axis=1) / row_sum[valid]
    return width


def attention_width_windowed_excess(width_windowed: np.ndarray, bin_centers: np.ndarray, window_radius_ms: float = 125.0) -> np.ndarray:
    """attention_width_windowed_per_query() minus the matching windowed
    uniform-attention null (same geometric-floor logic as
    attention_width_excess(), but computed only over each query's
    +/-window_radius_ms neighborhood instead of the full domain -- so it's
    the right null to compare width_windowed against, not
    attention_width_excess()'s full-domain null).

    Returns: (n_layers, n_heads, n_bins) array, ms.
    """
    dist = np.abs(bin_centers[None, :] - bin_centers[:, None])
    in_window = dist <= window_radius_ms
    with np.errstate(invalid="ignore"):
        uniform_null = np.where(in_window, dist, np.nan)
    uniform_null = np.nanmean(uniform_null, axis=1)  # (n_bins,)
    return width_windowed - uniform_null[None, None, :]


def attention_vs_lag(token_token_mean: np.ndarray, bin_centers: np.ndarray) -> Dict[str, np.ndarray]:
    """Collapse (query_bin, key_bin) attention into a 1D distribution over
    lag = key_time - query_time, per (layer, head), plus summary metrics:
      - lag_values: (n_lags,) the distinct lag values (bin_centers spacing)
      - lag_weight: (n_layers, n_heads, n_lags) attention mass at each lag,
        averaged (nanmean, ignoring off-diagonal bins with no trial data)
        over all (query_bin, key_bin) pairs sharing that lag
      - mean_abs_lag: (n_layers, n_heads) weighted mean |lag| (attention
        width the model actually spans)
      - median_lag: (n_layers, n_heads) lag at which cumulative |lag|-signed
        attention mass crosses 50%
      - mass_interval_80: (n_layers, n_heads, 2) [low, high] lag bounds
        containing the central 80% of attention mass
    Only covers the "does it look sensible" pass -- comparison against
    independently measured ACF timescales (discription.txt step 5) is not
    done here.
    """
    n_layers, n_heads, n_bins, _ = token_token_mean.shape
    lags = bin_centers[None, :] - bin_centers[:, None]  # (n_bins, n_bins), key - query

    lag_values = np.unique(np.round(lags, 6))
    lag_weight = np.full((n_layers, n_heads, len(lag_values)), np.nan)
    for li, lag in enumerate(lag_values):
        mask = np.isclose(lags, lag)
        for l in range(n_layers):
            for h in range(n_heads):
                vals = token_token_mean[l, h][mask]
                if np.any(~np.isnan(vals)):
                    lag_weight[l, h, li] = np.nanmean(vals)

    mean_abs_lag = np.full((n_layers, n_heads), np.nan)
    median_lag = np.full((n_layers, n_heads), np.nan)
    mass_interval_80 = np.full((n_layers, n_heads, 2), np.nan)
    for l in range(n_layers):
        for h in range(n_heads):
            w = lag_weight[l, h]
            valid = ~np.isnan(w)
            if not valid.any() or w[valid].sum() <= 0:
                continue
            wv, lv = w[valid], lag_values[valid]
            wv = np.clip(wv, 0, None)  # attention weights are non-negative; guard fp noise
            total = wv.sum()
            mean_abs_lag[l, h] = np.sum(np.abs(lv) * wv) / total
            order = np.argsort(lv)
            lv_s, wv_s = lv[order], wv[order]
            cum = np.cumsum(wv_s) / total
            median_lag[l, h] = lv_s[np.searchsorted(cum, 0.5)]
            mass_interval_80[l, h, 0] = lv_s[np.searchsorted(cum, 0.1)]
            mass_interval_80[l, h, 1] = lv_s[np.searchsorted(cum, 0.9)]

    return {
        "lag_values": lag_values,
        "lag_weight": lag_weight,
        "mean_abs_lag": mean_abs_lag,
        "median_lag": median_lag,
        "mass_interval_80": mass_interval_80,
    }


def mass_window_per_query(
    token_token_mean: np.ndarray, bin_centers: np.ndarray, mass_frac: float = 0.6
) -> Dict[str, np.ndarray]:
    """Per-query-time temporal-scale metric (see conversation record): for
    each (layer, head, query_bin), the SHORTEST contiguous window of key bins
    whose share of that query's real-token attention mass reaches
    `mass_frac` (default 60%) -- a coverage/quantile-based alternative to
    attention_width_per_query()'s weighted-mean-|lag|, less sensitive to a
    thin long tail dragging the mean around, and closer in spirit to how a
    decay timescale is usually reported for autocorrelation.

    Unlike mass_interval_80 in attention_vs_lag() (which collapses every
    query bin into one distribution over LAG before finding an interval),
    this keeps query time as the x-axis, same as attention_width_per_query(),
    and finds the window directly in the (query_bin, key_bin) heatmap without
    assuming it's centered on the query -- the window can sit off to one side
    for skewed/asymmetric attention. See mass_window_symmetric_per_query()
    for the centered/ACF-style alternative, computed the same way, meant to
    be compared side by side with this one.

    As with attention_width_per_query(), this operates on the already
    trial-averaged token_token_mean (real tokens only, CLS/padding excluded
    from both axes -- see module docstring), not on individual queries one at
    a time, for consistency with the rest of this module and because that's
    what's saved in attention_summary.npz -- no re-run of inference needed.

    Returns:
      window_ms: (n_layers, n_heads, n_bins) shortest window length (ms)
                 reaching mass_frac; nan where a query bin had no mass.
      window_center_offset_ms: (n_layers, n_heads, n_bins) offset (ms) of
                 that window's midpoint from the query's own time -- 0 means
                 centered exactly on the query; nonzero means the minimal
                 window is skewed toward earlier (-) or later (+) keys.
      mass_frac: the threshold used (echoed back for convenience).
    """
    n_layers, n_heads, n_bins, _ = token_token_mean.shape
    bin_ms = bin_centers[1] - bin_centers[0]
    window_ms = np.full((n_layers, n_heads, n_bins), np.nan)
    offset_ms = np.full((n_layers, n_heads, n_bins), np.nan)

    for l in range(n_layers):
        for h in range(n_heads):
            for qb in range(n_bins):
                w = np.clip(np.nan_to_num(token_token_mean[l, h, qb], nan=0.0), 0, None)
                total = w.sum()
                if total <= 0:
                    continue
                p = w / total
                cum = np.concatenate([[0.0], np.cumsum(p)])
                best_len, best_center = None, None
                for a in range(n_bins):
                    for b in range(a, n_bins):
                        if cum[b + 1] - cum[a] + 1e-9 >= mass_frac:
                            length = (b - a + 1) * bin_ms
                            if best_len is None or length < best_len:
                                best_len = length
                                best_center = (bin_centers[a] + bin_centers[b]) / 2.0
                            break  # smallest b for this a reaching mass_frac -- larger b only grows length
                if best_len is not None:
                    window_ms[l, h, qb] = best_len
                    offset_ms[l, h, qb] = best_center - bin_centers[qb]
    return {"window_ms": window_ms, "window_center_offset_ms": offset_ms, "mass_frac": mass_frac}


def mass_window_symmetric_per_query(
    token_token_mean: np.ndarray, bin_centers: np.ndarray, mass_frac: float = 0.6
) -> Dict[str, np.ndarray]:
    """Companion to mass_window_per_query(): the shortest window when forced
    to stay CENTERED on the query -- radius r expands in |lag| until keys
    with |key_time - query_time| <= r capture mass_frac of that query's
    real-token attention mass; window = 2r. Directly comparable to a
    symmetric autocorrelation width, unlike mass_window_per_query()'s window,
    which is free to sit off-center. Meant to be plotted alongside that
    function's output, not as a replacement for it.

    Returns: {"window_ms": (n_layers, n_heads, n_bins), "mass_frac": ...}
    """
    n_layers, n_heads, n_bins, _ = token_token_mean.shape
    window_ms = np.full((n_layers, n_heads, n_bins), np.nan)

    for l in range(n_layers):
        for h in range(n_heads):
            for qb in range(n_bins):
                w = np.clip(np.nan_to_num(token_token_mean[l, h, qb], nan=0.0), 0, None)
                total = w.sum()
                if total <= 0:
                    continue
                p = w / total
                dist = np.abs(bin_centers - bin_centers[qb])
                for r in np.unique(dist):
                    if p[dist <= r].sum() + 1e-9 >= mass_frac:
                        window_ms[l, h, qb] = 2 * r
                        break
    return {"window_ms": window_ms, "mass_frac": mass_frac}


def mass_fraction_in_window_per_query(
    token_token_mean: np.ndarray, bin_centers: np.ndarray, window_ms: float
) -> np.ndarray:
    """The inverse operation of mass_window_symmetric_per_query(): instead of
    fixing a mass fraction and solving for the window size, this fixes the
    window size and solves for the mass fraction. For each (layer, head,
    query_bin), what share of that query's real-token attention mass falls
    within a symmetric window of the given total width, centered on the
    query (radius = window_ms / 2, keys with |key_time - query_time| <=
    radius) -- same centered/ACF-style convention as
    mass_window_symmetric_per_query(), just run in the other direction.

    As with the other per-query metrics in this module, this operates on the
    already trial-averaged token_token_mean (real tokens only), so it can be
    computed directly from a saved attention_summary.npz -- no re-run of
    inference needed.

    Returns: (n_layers, n_heads, n_bins) array in [0, 1]; nan where a query
    bin had no attention mass at all.
    """
    n_layers, n_heads, n_bins, _ = token_token_mean.shape
    radius = window_ms / 2.0
    frac = np.full((n_layers, n_heads, n_bins), np.nan)

    for l in range(n_layers):
        for h in range(n_heads):
            for qb in range(n_bins):
                w = np.clip(np.nan_to_num(token_token_mean[l, h, qb], nan=0.0), 0, None)
                total = w.sum()
                if total <= 0:
                    continue
                p = w / total
                dist = np.abs(bin_centers - bin_centers[qb])
                frac[l, h, qb] = p[dist <= radius].sum()
    return frac


def mass_sum_in_window_per_query(
    token_token_mean: np.ndarray,
    bin_centers: np.ndarray,
    window_ms: float,
    query_min_ms: float = None,
    query_max_ms: float = None,
) -> np.ndarray:
    """No-softmax counterpart of mass_fraction_in_window_per_query() -- for
    architectures whose attn_maps are never normalized to sum to 1 per query
    (e.g. src/model_qknorm.py's signed, unbounded cosine weights), dividing
    by the query's own row-total would silently reintroduce a
    softmax-flavored renormalization the model never does. Per conversation
    record: for the no-softmax model, just SUM the raw attention weights
    that fall inside the window -- do NOT divide by the row total.

    For each (layer, head, query_bin) with bin_centers[qb] in
    [query_min_ms, query_max_ms] (inclusive; None means unbounded on that
    side), sums token_token_mean[l, h, qb, :] over keys within a symmetric
    window of the given total width centered on the query (radius =
    window_ms / 2, keys with |key_time - query_time| <= radius) -- same
    centered convention as mass_fraction_in_window_per_query(), just without
    the clip-negatives-then-normalize step, since these weights are signed
    and meaningful as raw magnitudes.

    Returns: (n_layers, n_heads, n_bins) array of raw weight sums; nan for
    query bins outside [query_min_ms, query_max_ms].
    """
    n_layers, n_heads, n_bins, _ = token_token_mean.shape
    radius = window_ms / 2.0
    out = np.full((n_layers, n_heads, n_bins), np.nan)

    for qb in range(n_bins):
        qt = bin_centers[qb]
        if query_min_ms is not None and qt < query_min_ms:
            continue
        if query_max_ms is not None and qt > query_max_ms:
            continue
        dist = np.abs(bin_centers - qt)
        in_window = dist <= radius
        for l in range(n_layers):
            for h in range(n_heads):
                w = np.nan_to_num(token_token_mean[l, h, qb], nan=0.0)
                out[l, h, qb] = w[in_window].sum()
    return out


def density_correct_key_axis(token_token_mean: np.ndarray, psth: np.ndarray) -> np.ndarray:
    """Fix for the firing-rate/spike-density confound (see conversation
    record and scripts/check_firing_rate_confound.py): raw attention mass
    tracks population PSTH substantially (mean corr(M, PSTH) = 0.58 in layer
    0, 0.77 in layer 1 across the 16-session HVA sweep), so any width/lag/
    window metric built directly from token_token_mean partly reflects
    "there were more keys here," not purely a learned temporal preference.

    check_firing_rate_confound.py's Abar(t) = M(t)/PSTH(t) already showed a
    real, density-independent band survives -- but that's collapsed over
    query time. This applies the same correction to the KEY axis of the
    full (query_bin, key_bin) heatmap directly, at every query time, so it
    can be fed into attention_width_excess() / mass_window_per_query() /
    mass_window_symmetric_per_query() exactly like the raw heatmap, giving
    density-corrected versions of those metrics for direct before/after
    comparison -- see scripts/plot_density_corrected_temporal_scale.py.

    corrected[q, k] = token_token_mean[q, k] / (psth[k] / mean(psth))
    i.e. divide each key bin's attention by how much spike density was even
    available there, relative to the trial average. psth must be computed
    for the SAME session/test-split/bin edges as token_token_mean (e.g. via
    scripts/check_firing_rate_confound.py's psth_counts()) -- it is not
    saved in attention_summary.npz, so callers must recompute or pass it in.

    Returns an array the same shape as token_token_mean, nan where psth[k]
    is 0 (no keys ever available there -- undefined, not zero).
    """
    norm_psth = psth / psth.mean()
    with np.errstate(invalid="ignore", divide="ignore"):
        corrected = np.where(norm_psth[None, None, None, :] > 0, token_token_mean / norm_psth[None, None, None, :], np.nan)
    return corrected


def mass_window_symmetric_uniform_null(bin_centers: np.ndarray, mass_frac: float) -> np.ndarray:
    """Geometric null for mass_window_symmetric_per_query() (see conversation
    record): the window length (ms) a query at each time bin would need to
    reach mass_frac under a purely UNIFORM attention assumption -- every bin
    gets equal weight 1/n_bins, no attention data involved at all. Exactly
    the coverage-window analogue of attention_width_excess()'s uniform_null
    (dist.mean(axis=1)): both isolate whatever's guaranteed by trial-
    boundary geometry alone (a query near an edge has fewer nearby bins to
    draw from, so even a uniform/no-preference attender needs a much wider
    symmetric window there) so it can be subtracted from the real,
    attention-derived curve. See mass_window_symmetric_per_query()'s
    docstring for why the centered/symmetric reading specifically needs this
    correction (confirmed empirically: the raw centered-window curve balloons
    to ~280ms near trial edges vs ~110-150ms mid-trial, purely from this
    effect -- scripts/plot_mass_window_centered_sweep.py subtracts this null
    out before presenting the result).

    Returns: (n_bins,) window length (ms) = 2*r, where r is the smallest
    radius such that the bins within r of the query bin make up >= mass_frac
    of all n_bins bins. Deterministic given (bin_centers, mass_frac) --
    identical for every session/layer/head, so no session-level variation to
    average over.
    """
    n_bins = len(bin_centers)
    null = np.zeros(n_bins)
    for qb in range(n_bins):
        dist = np.abs(bin_centers - bin_centers[qb])
        for r in np.unique(dist):
            if (dist <= r).sum() / n_bins + 1e-9 >= mass_frac:
                null[qb] = 2 * r
                break
    return null
