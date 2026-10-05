"""
One-off export for the attention-analysis HTML dashboard (conversation
record, 2026-08-31): pulls together, for every (condition, session) that has
an attention_summary.npz, both the RAW and DENSITY-CORRECTED versions of all
four analyses discussed:
  1. token_token_mean heatmap (per layer/head)
  2. attention_width_per_query ("temporal width": attention-weighted mean
     |lag| per query time, using this project's original definition)
  3. mass_fraction_in_window_per_query at a fixed 50ms window
  4. mass_window_symmetric_per_query at a fixed 40% mass fraction

Density correction (density_correct_key_axis) needs a PSTH computed on
EXACTLY the spikes/test-split the checkpoint actually saw:
  - real:        real spikes,     split stratified on real labels
  - shufspikes:  time-shuffled spikes (train_shuffled_spikes.shuffle_spike_times,
                 same seed), split stratified on real labels
  - shuflabels:  real spikes (untouched), split stratified on SHUFFLED labels
                 (train_shuffled_labels.shuffle_labels, same seed)
This mirrors plot_attention.py / plot_attention_shuffled.py /
plot_attention_shuffledlabels.py's own split logic exactly so the PSTH lines
up with the token_token_mean already saved in each session's
attention_summary.npz.

Update 2026-08-31 (per conversation record): every session used here MUST be
a --buffer-ms 250 extraction (750ms span, t0_ms=-250, 75 10ms bins covering
[-250, 500) -- pre-stimulus buffer, the 250ms "current trial", and a
symmetric post-trial buffer). Sessions still only extracted from the older,
un-buffered checkpoints (25 bins, [0,250) only) are SKIPPED entirely per
condition -- consistency across conditions matters more than session count,
and coverage fills in over time as more buf250 checkpoints finish training.

Also per conversation record: attention_width_per_query /
mass_fraction_in_window_per_query / mass_window_symmetric_per_query and the
density-correction PSTH are all computed over the FULL 75-bin buffered
domain, not a cropped one -- a query at the trial edge (t=0 or t=250) then
has just as much real neighboring context (from the buffer) as a mid-trial
query, removing the artificial boundary inflation that a hard crop would
reintroduce (see src/attention.py's mass_window_symmetric_uniform_null()
docstring on this exact effect). Only AFTER computing on the full domain do
we slice the per-query OUTPUT curves down to the [0, 250) "current trial"
sub-range for width/mfrac/mwin (25 points) -- that's the region the metric
is actually about. The heatmap is kept at full 75x75 resolution instead (not
sliced) so the dashboard can draw the trial boundary as two reference lines
over real buffer context on either side, per conversation record.

Writes ONE json file (results/attention/dashboard_data.json) with all arrays
base64-encoded float32 for compactness:
{
  "bin_centers_full": [...],   # 75 values, ms, full buffered domain -- heatmaps
  "bin_centers": [...],        # 25 values, ms, [0,250) current trial -- width/mfrac/mwin
  "trial_bounds_ms": [0, 250],
  "conditions": {
    "real": {
      "sessions": ["732592105", ...],
      "cluster_assignment": {sid: [[layer0 perm x4 heads], [layer1 perm x4 heads]]},  # perm[raw_head]=cluster id
      "raw":      {"heatmap": {sid: b64}, "width": {sid: b64}, "mfrac": {sid: b64}, "mwin": {sid: b64},
                   "cluster_mean": b64},   # (n_layers, n_clusters, 75, 75) cross-session mean, aligned not index-grouped
      "corrected":{same shape}
    },
    "shufspikes": {...},
    "shuflabels": {...}
  }
}
heatmap b64 decodes to float32[n_layers*n_heads*75*75]
width/mfrac/mwin b64 decode to float32[n_layers*n_heads*25]

Usage:
    python scripts/export_dashboard_data.py
"""
import base64
import glob
import itertools
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from data import SessionData
from splits import stratified_trial_split
from attention import (
    attention_width_per_query,
    mass_fraction_in_window_per_query,
    mass_window_symmetric_per_query,
    density_correct_key_axis,
)

HERE = os.path.dirname(__file__)
CACHE_DIR = os.path.join(HERE, "..", "cache")
ATTN_DIR = os.path.join(HERE, "..", "results", "attention")
MASS_WINDOW_MS = 50.0
MASS_FRAC = 0.40

sys.path.insert(0, HERE)
from train_shuffled_spikes import shuffle_spike_times  # noqa: E402
from train_shuffled_labels import shuffle_labels  # noqa: E402


def b64(arr):
    return base64.b64encode(np.asarray(arr, dtype=np.float32).tobytes()).decode("ascii")


# ---------------------------------------------------------------------------
# Head alignment (per conversation record): generalizes scripts/
# check_head_alignment.py from 1D attention_width_excess curves to the full
# 2D (query, key) heatmap, so "head 0 from session A" and "head 0 from
# session B" can be meaningfully averaged together -- or not, if they turn
# out to be functionally different heads that just share an index. Run
# separately PER CONDITION: each of train.py/train_shuffled_spikes.py/
# train_shuffled_labels.py calls set_seed(seed) before constructing the
# shared 4-head encoder (confirmed by inspection), so within one condition
# every session's 4 heads start from bit-identical weights -- the same
# precondition that makes this a well-posed alignment problem, not assumed
# to transfer, applies independently to each condition's own model family.
def cosine_dist(a: np.ndarray, b: np.ndarray) -> float:
    a = a.ravel() - a.mean()
    b = b.ravel() - b.mean()
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 1.0
    return 1.0 - float(np.dot(a, b) / (na * nb))


def best_perm(actual, ref):
    """actual, ref: (n_heads, ...) same trailing shape. Returns the
    permutation of actual's heads onto ref's slots minimizing mean cosine
    distance -- exhaustive over n_heads! (24 for n_heads=4), exact."""
    n_heads = actual.shape[0]
    cost_matrix = np.array([[cosine_dist(actual[i], ref[j]) for j in range(n_heads)] for i in range(n_heads)])
    best, best_cost = None, None
    for perm in itertools.permutations(range(n_heads)):
        cost = np.mean([cost_matrix[i, perm[i]] for i in range(n_heads)])
        if best_cost is None or cost < best_cost:
            best, best_cost = perm, cost
    return best, best_cost


def consensus_align(heads_by_session: dict, n_heads: int, max_iter: int = 20):
    """heads_by_session: {sid: (n_heads, ...) array}. Returns
    (assignments: {sid: perm}, cluster_ref: (n_heads, ...) converged mean per
    cluster) via the same Lloyd's-style consensus as check_head_alignment.py:
    perm[i] = which cluster session sid's raw head i was assigned to."""
    sessions = list(heads_by_session.keys())
    ref = np.mean([heads_by_session[s] for s in sessions], axis=0)  # naive index-mean init
    assignments = None
    for _ in range(max_iter):
        new_assignments = {s: best_perm(heads_by_session[s], ref)[0] for s in sessions}
        if new_assignments == assignments:
            break
        assignments = new_assignments
        buckets = [[] for _ in range(n_heads)]
        for s in sessions:
            for i, cluster in enumerate(assignments[s]):
                buckets[cluster].append(heads_by_session[s][i])
        ref = np.stack([np.mean(b, axis=0) for b in buckets])
    return assignments, ref


def psth_counts(spikes, test_idx, edges):
    sel = spikes[test_idx]
    per_ms = sel.sum(axis=(0, 1)).astype(np.float64)
    n_time = per_ms.shape[0]
    bin_ms = edges[1] - edges[0]
    n_bins = len(edges) - 1
    return per_ms.reshape(n_bins, int(round(bin_ms))).sum(axis=1)


def _trailing_session_id(dirname):
    """Dir names are '{checkpoint_name}_{session_id}' and checkpoint_name
    itself often starts with the session id (e.g. buf250 checkpoints ->
    '737581020_HVA_shuffledspikes_seed0_buf250_737581020') -- the session id
    is always the LAST underscore-separated, all-digit token."""
    tok = dirname.rsplit("_", 1)[-1]
    return tok if tok.isdigit() else None


def discover_sessions():
    real, shufspikes, shuflabels = {}, {}, {}
    for d in sorted(glob.glob(os.path.join(ATTN_DIR, "*_HVA_seed0*"))):
        base = os.path.basename(d)
        if "shuffled" in base or "multisession" in base or "buf50_" in base:
            continue
        sid = _trailing_session_id(base)
        if sid:
            real[sid] = d
    for d in sorted(glob.glob(os.path.join(ATTN_DIR, "*_HVA_shuffledspikes_seed0*"))):
        base = os.path.basename(d)
        sid = _trailing_session_id(base)
        if sid:
            shufspikes[sid] = d
    for d in sorted(glob.glob(os.path.join(ATTN_DIR, "*_HVA_shuffledlabels_seed0*"))):
        base = os.path.basename(d)
        sid = _trailing_session_id(base)
        if sid:
            shuflabels[sid] = d
    return {"real": real, "shufspikes": shufspikes, "shuflabels": shuflabels}


def get_test_idx_and_spikes(condition, session_id, use_buf250):
    cache_path = os.path.join(CACHE_DIR, f"{session_id}_HVA_buf250.npz") if use_buf250 \
        else os.path.join(CACHE_DIR, f"{session_id}_HVA.npz")
    d = SessionData.load(cache_path)
    if condition == "real":
        splits = stratified_trial_split(d.combined_labels(), seed=0, val_frac=0.15, test_frac=0.15)
        return d.spikes, splits.test
    if condition == "shufspikes":
        spikes = shuffle_spike_times(d.spikes.copy(), seed=0)
        splits = stratified_trial_split(d.combined_labels(), seed=0, val_frac=0.15, test_frac=0.15)
        return spikes, splits.test
    if condition == "shuflabels":
        d.row_labels, d.col_labels = shuffle_labels(d.row_labels, d.col_labels, seed=0)
        splits = stratified_trial_split(d.combined_labels(), seed=0, val_frac=0.15, test_frac=0.15)
        return d.spikes, splits.test
    raise ValueError(condition)


def main():
    found = discover_sessions()
    for cond, sess in found.items():
        print(f"{cond}: {len(sess)} sessions -> {sorted(sess.keys())}")

    out = {"bin_centers_full": None, "bin_centers": None, "trial_bounds_ms": [0, 250], "conditions": {}}

    for cond, sess_dirs in found.items():
        cond_out = {
            "sessions": [],
            "raw": {"heatmap": {}, "width": {}, "mfrac": {}, "mwin": {}},
            "corrected": {"heatmap": {}, "width": {}, "mfrac": {}, "mwin": {}},
            "cluster_assignment": {},  # sid -> [[layer0 perm x4], [layer1 perm x4]]
        }
        raw_full_by_session = {}       # sid -> (n_layers, n_heads, B, B), kept for alignment + cluster-mean
        corrected_full_by_session = {}
        for sid in sorted(sess_dirs.keys(), key=lambda x: int(x)):
            npz_path = os.path.join(sess_dirs[sid], "attention_summary.npz")
            if not os.path.exists(npz_path):
                print(f"  [skip] {cond}/{sid}: no attention_summary.npz")
                continue
            npz = np.load(npz_path)
            mean_full = npz["token_token_mean"]  # (L,H,B,B)
            centers_full = npz["bin_centers"]

            # Consistency requirement (conversation record): only buf250
            # (75-bin, full [-250,500) buffered) extractions are used at all,
            # for every condition. Older un-buffered (25-bin, [0,250)-only)
            # sessions are skipped outright rather than cropped down to
            # match -- cropping would just reintroduce the boundary problem
            # this whole change exists to remove.
            if len(centers_full) != 75:
                print(f"  [skip] {cond}/{sid}: not a buf250 (75-bin) extraction (has {len(centers_full)} bins)")
                continue
            if out["bin_centers_full"] is None:
                out["bin_centers_full"] = centers_full.tolist()
            trial_mask = (centers_full >= 0) & (centers_full < 250)
            centers_trial = centers_full[trial_mask]
            if out["bin_centers"] is None:
                out["bin_centers"] = centers_trial.tolist()

            # ---- raw: compute over the FULL domain, then slice the per-query
            # curves down to the current-trial sub-range. The heatmap itself
            # keeps the full domain (used for the boundary-marked figure). ----
            width_full = attention_width_per_query(mean_full, centers_full)
            mfrac_full = mass_fraction_in_window_per_query(mean_full, centers_full, MASS_WINDOW_MS)
            mwin_full = mass_window_symmetric_per_query(mean_full, centers_full, mass_frac=MASS_FRAC)["window_ms"]
            width_raw = width_full[:, :, trial_mask]
            mfrac_raw = mfrac_full[:, :, trial_mask]
            mwin_raw = mwin_full[:, :, trial_mask]

            # ---- density correction (also full-domain PSTH) ----
            try:
                use_buf250 = True
                spikes, test_idx = get_test_idx_and_spikes(cond, sid, use_buf250)
                bin_ms = centers_full[1] - centers_full[0]
                edges_full = np.concatenate([centers_full - bin_ms / 2, [centers_full[-1] + bin_ms / 2]])
                psth_full = psth_counts(spikes, test_idx, edges_full)
                corrected_full = density_correct_key_axis(mean_full, psth_full)
            except Exception as e:
                print(f"  [density-correction FAILED] {cond}/{sid}: {e}")
                continue

            corrected_full_clean = np.nan_to_num(corrected_full, nan=0.0)
            width_corr_full = attention_width_per_query(corrected_full_clean, centers_full)
            mfrac_corr_full = mass_fraction_in_window_per_query(corrected_full_clean, centers_full, MASS_WINDOW_MS)
            mwin_corr_full = mass_window_symmetric_per_query(corrected_full_clean, centers_full, mass_frac=MASS_FRAC)["window_ms"]
            width_corr = width_corr_full[:, :, trial_mask]
            mfrac_corr = mfrac_corr_full[:, :, trial_mask]
            mwin_corr = mwin_corr_full[:, :, trial_mask]

            cond_out["sessions"].append(sid)
            cond_out["raw"]["heatmap"][sid] = b64(mean_full)
            cond_out["raw"]["width"][sid] = b64(width_raw)
            cond_out["raw"]["mfrac"][sid] = b64(mfrac_raw)
            cond_out["raw"]["mwin"][sid] = b64(mwin_raw)
            cond_out["corrected"]["heatmap"][sid] = b64(corrected_full_clean)
            cond_out["corrected"]["width"][sid] = b64(width_corr)
            cond_out["corrected"]["mfrac"][sid] = b64(mfrac_corr)
            cond_out["corrected"]["mwin"][sid] = b64(mwin_corr)
            raw_full_by_session[sid] = mean_full
            corrected_full_by_session[sid] = corrected_full_clean
            print(f"  [ok] {cond}/{sid}")

        # ---- head alignment + cluster-mean heatmap, per layer, per condition ----
        n_sessions_aligned = len(raw_full_by_session)
        if n_sessions_aligned >= 2:
            n_layers, n_heads = next(iter(raw_full_by_session.values())).shape[:2]
            assignments_by_layer = []
            raw_cluster_means, corr_cluster_means = [], []
            for l in range(n_layers):
                heads_by_session = {sid: arr[l] for sid, arr in raw_full_by_session.items()}  # sid -> (n_heads,B,B)
                assignments, _ = consensus_align(heads_by_session, n_heads)
                assignments_by_layer.append(assignments)
                n_identity = sum(1 for p in assignments.values() if p == tuple(range(n_heads)))
                print(f"  [align] {cond} layer {l}: identity permutation held for {n_identity}/{n_sessions_aligned} sessions")

                raw_buckets = [[] for _ in range(n_heads)]
                corr_buckets = [[] for _ in range(n_heads)]
                for sid, perm in assignments.items():
                    for head_i, cluster in enumerate(perm):
                        raw_buckets[cluster].append(raw_full_by_session[sid][l, head_i])
                        corr_buckets[cluster].append(corrected_full_by_session[sid][l, head_i])
                raw_cluster_means.append(np.stack([np.mean(b, axis=0) for b in raw_buckets]))
                corr_cluster_means.append(np.stack([np.mean(b, axis=0) for b in corr_buckets]))

            # sid -> [[layer0 perm], [layer1 perm], ...], perm[raw_head] = cluster id
            for sid in raw_full_by_session:
                cond_out["cluster_assignment"][sid] = [list(assignments_by_layer[l][sid]) for l in range(n_layers)]
            cond_out["raw"]["cluster_mean"] = b64(np.stack(raw_cluster_means))       # (n_layers, n_heads, B, B)
            cond_out["corrected"]["cluster_mean"] = b64(np.stack(corr_cluster_means))
        else:
            print(f"  [align] {cond}: fewer than 2 sessions, skipping head alignment")

        out["conditions"][cond] = cond_out

    out_path = os.path.join(ATTN_DIR, "dashboard_data.json")
    with open(out_path, "w") as f:
        json.dump(out, f)
    size_mb = os.path.getsize(out_path) / 1e6
    print(f"\nwrote {out_path} ({size_mb:.2f} MB)")
    for cond, cond_out in out["conditions"].items():
        print(f"  {cond}: {len(cond_out['sessions'])} sessions")


if __name__ == "__main__":
    main()
