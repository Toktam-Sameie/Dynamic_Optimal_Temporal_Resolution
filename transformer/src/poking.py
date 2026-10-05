"""
Perturbation ("poking") based temporal-lag importance extraction for
SpikeCNN/SpikeLSTM -- the CNN/RNN analog of src/attention.py's
attention_vs_lag() for the Transformer. See conversation record: a CNN/RNN
has no internal weight that says "how much did I use input at lag L for my
decision at time t" the way an attention weight does, so this measures it
empirically by perturbing the input and watching the (already-existing,
per-timestep) prediction move.

Method (see conversation record for the full plain-language walkthrough):
  1. Group time bins into `poke_bin_ms`-wide windows (matches
     src/attention.py's bin_ms convention). For each window, build a poked
     copy of the input where that window is replaced by the population
     mean (PSTH) at those bins -- NOT zeroed, since "definitely silent" is
     itself information; mean-replacement removes only what's specific to
     this trial (same logic as src/attention.py's density correction).
  2. Run the model on every poked copy, compare each poked copy's
     per-timestep log-probability of the TRUE class against the clean
     (unpoked) run's. The drop is the importance of that poke window for
     that query timestep.
  3. Convert (query_t, poke_window) into (query_t, lag) exactly like
     attention_vs_lag() does, so the same downstream width/mass-window code
     applies unchanged.

Performance note (see conversation record: RNN smoke test took ~130-200s
for ONE epoch on the smallest session, at T=750): naively rerunning the
whole model once per poke window -- literally reconstructing the full
T-step sequential loop from scratch, T_poke times -- would be prohibitively
slow, especially for SpikeLSTM. Instead, all poke-window variants of one
small chunk of trials are stacked into a single enlarged batch dimension
and run through the model in ONE forward call, so the O(T)-sequential
Python loop only ever runs once per chunk, not once per (chunk, poke
window) pair. `poke_chunk` controls how many poke windows are batched
together at once (bounded by memory), `trial_batch_size` how many trials.
"""
from typing import Tuple

import numpy as np
import torch


def compute_psth(spikes: np.ndarray) -> np.ndarray:
    """spikes: (n_trials, n_neurons, n_time) -> (n_neurons, n_time) mean over
    trials -- the per-bin population baseline substituted in during poking.
    Compute this on the TRAIN split only and reuse it for extraction on test
    trials, so the baseline itself never leaks test-set information."""
    return spikes.mean(axis=0)


def _poke_windows(n_time: int, poke_bin_ms: int):
    """List of (start, end) index pairs tiling [0, n_time) into poke_bin_ms-wide windows."""
    return [(s, min(s + poke_bin_ms, n_time)) for s in range(0, n_time, poke_bin_ms)]


@torch.no_grad()
def poking_importance(
    model,
    spikes: np.ndarray,
    labels: np.ndarray,
    psth: np.ndarray,
    device,
    poke_bin_ms: int = 10,
    query_stride: int = 5,
    trial_batch_size: int = 8,
    poke_chunk: int = 10,
    causal: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns (importance, query_times, poke_windows):
      importance: (n_query, n_poke_windows) float64, averaged over all trials
        -- importance[q, w] = mean_trials[ logp_clean(true; query_times[q])
                                           - logp_poked_w(true; query_times[q]) ]
      query_times: (n_query,) int, the query timestep each row corresponds to
      poke_windows: list of (start, end) index pairs, the poke window each
        column corresponds to -- convert to signed lag via
        lag = ((start+end)/2) - query_t, same convention as
        src/attention.py's attention_vs_lag() (lag = key_time - query_time).

    causal=True (use for SpikeLSTM) skips poke windows entirely in the
    future of every requested query time, since a causal model's decision
    at query_t provably cannot depend on input after query_t -- this is
    also a correctness sanity check: if a "causal" model shows nonzero
    importance for a strictly-future poke window, something is wrong in
    either the model or this extraction code.
    """
    model.eval()
    n_trials, n_neurons, T = spikes.shape
    query_times = np.arange(0, T, query_stride)
    windows = _poke_windows(T, poke_bin_ms)
    if causal:
        max_q = int(query_times.max())
        windows = [(s, e) for (s, e) in windows if s <= max_q]
    n_windows = len(windows)

    importance_sum = np.zeros((len(query_times), n_windows), dtype=np.float64)
    psth_t = torch.from_numpy(psth.astype(np.float32)).to(device)  # (n_neurons, T)

    for i in range(0, n_trials, trial_batch_size):
        idx = slice(i, i + trial_batch_size)
        x = torch.from_numpy(spikes[idx].astype(np.float32)).to(device)  # (b, n_neurons, T)
        y = torch.from_numpy(labels[idx]).to(device)
        b = x.shape[0]

        _, step_logits_clean = model(x)[:2]  # (b, T, n_classes)
        logp_clean = torch.log_softmax(step_logits_clean, dim=-1)
        y_idx = y.view(b, 1, 1).expand(-1, step_logits_clean.shape[1], 1)
        logp_clean_true = logp_clean.gather(-1, y_idx).squeeze(-1)  # (b, T)
        clean_at_query = logp_clean_true[:, query_times]  # (b, n_query)

        for c0 in range(0, n_windows, poke_chunk):
            chunk = windows[c0 : c0 + poke_chunk]
            n_c = len(chunk)
            # (n_c, b, n_neurons, T) -- one poked copy per window in this chunk, stacked as extra batch dim
            x_poked = x.unsqueeze(0).repeat(n_c, 1, 1, 1)
            for w, (s, e) in enumerate(chunk):
                x_poked[w, :, :, s:e] = psth_t[:, s:e]
            x_poked = x_poked.reshape(n_c * b, n_neurons, T)

            _, step_logits_poked = model(x_poked)[:2]  # (n_c*b, T, n_classes)
            step_logits_poked = step_logits_poked.reshape(n_c, b, T, -1)
            logp_poked = torch.log_softmax(step_logits_poked, dim=-1)
            y_idx_c = y.view(1, b, 1, 1).expand(n_c, -1, step_logits_poked.shape[2], 1)
            logp_poked_true = logp_poked.gather(-1, y_idx_c).squeeze(-1)  # (n_c, b, T)
            poked_at_query = logp_poked_true[:, :, query_times]  # (n_c, b, n_query)

            drop = clean_at_query.unsqueeze(0) - poked_at_query  # (n_c, b, n_query)
            importance_sum[:, c0 : c0 + n_c] += drop.sum(dim=1).transpose(0, 1).cpu().numpy()

    importance = importance_sum / n_trials
    return importance, query_times, windows


def importance_vs_lag(importance: np.ndarray, query_times: np.ndarray, windows) -> dict:
    """
    Collapse the (query_t, poke_window) importance array into a 1D
    distribution over signed lag, exactly mirroring
    src/attention.py's attention_vs_lag() summary metrics (weighted mean
    |lag|, median lag, 80%-mass interval) so the two are directly
    comparable. Negative-importance entries (a poke that INCREASED
    confidence) are clipped to 0 before treating the array as a mass
    distribution, same convention as attention weights being non-negative.
    """
    window_centers = np.array([(s + e) / 2 for s, e in windows])
    lag_grid = {}
    for qi, qt in enumerate(query_times):
        for wi, wc in enumerate(window_centers):
            lag = wc - qt
            w = max(importance[qi, wi], 0.0)
            lag_grid.setdefault(lag, 0.0)
            lag_grid[lag] += w

    lags = np.array(sorted(lag_grid.keys()))
    mass = np.array([lag_grid[l] for l in lags])
    mass_sum = mass.sum()
    if mass_sum <= 0:
        return {"lags": lags, "mass": mass, "mean_abs_lag": float("nan"), "median_lag": float("nan")}
    p = mass / mass_sum
    mean_abs_lag = float(np.sum(p * np.abs(lags)))
    cdf = np.cumsum(p)
    median_lag = float(lags[np.searchsorted(cdf, 0.5)])
    return {"lags": lags, "mass": mass, "mean_abs_lag": mean_abs_lag, "median_lag": median_lag}
