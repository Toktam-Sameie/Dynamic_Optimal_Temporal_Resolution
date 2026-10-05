"""
Build one compact per-(session, region) cache file from the raw Split-Merge
Data.npz arrays, POOLED across all 9 "location group" subfolders and relabeled
by absolute Gabor grid position.

Raw array layout (see generate_data_gabor/Optimization_sweeping_merging_..._all_visuals.py,
lines ~346-354): each row is [previous_stim | current_stim | next_stim], each
segment 250 samples at 1 ms bins -> total length 750. Only the middle third
(indices 250:500) belongs to the trial we're decoding; previous/next were only
concatenated in the original pipeline to support edge-safe sliding windows and
are dropped here BY DEFAULT.

--buffer-ms (see conversation record): the attention-vs-lag analysis found
that queries near the trial edges (t~0, t~250) show inflated temporal-scale
metrics purely because there's no real neural data on one side of them to
attend to -- a trial-boundary artifact, not a learned effect (this was
handled post-hoc so far with a geometric-null correction, e.g.
src/attention.py's attention_width_excess()/mass_window_symmetric_uniform_null()).
--buffer-ms fixes this closer to the source: it keeps `buffer_ms` of REAL
neural data from previous_stim/next_stim on each side instead of discarding
it, so a query near t=0 or t=250 has real neighboring key tokens instead of
hitting a hard wall. IMPORTANT CAVEAT: previous_stim/next_stim are the
evoked response to the ADJACENT Gabor trials, not neutral background --
keeping too much risks the model learning to exploit cross-trial sequential
structure as a decoding shortcut, which would no longer reflect this
stimulus's own temporal dynamics. Keep buffer_ms small (tens of ms) and treat
it as key-only context, not something to be treated as a scored query
position -- the label always refers to the current (middle) stimulus only,
regardless of buffer_ms.

We deliberately do NOT keep the old Train_outputs/Test_outputs (they encode a
pairwise-ordering scheme specific to the old logistic-regression pipeline and
are regenerated randomly on every run of that code, so they're not
reproducible). Train/val/test splitting is instead done at load time inside
src/splits.py, from a fixed seed, on top of this single cached file.

Location-group structure (see ~/my_project/Split_Merge/generate_extended_data.py,
lines ~278-287): the full stimulus set covers an 81-position 9x9 Gabor grid
(row, col each 0..8), split at generation time into 9 non-overlapping "group"
folders `Initial_Data_{a}_{b}_order_classes` for a,b in 0..2. Within a group,
the 9 "classes" (data.shape[0]) are a fixed stride-3 sub-sample of the grid:

    for i in range(3):
        for j in range(3):
            positions.append((a + i*3, b + j*3))

i.e. local class k (=3*i+j) in group (a, b) is ALWAYS absolute grid position
    row = a + 3*(k // 3)
    col = b + 3*(k % 3)
This is a fixed formula, not arbitrary per group, and the 9 groups tile all
81 positions with no overlap (9 groups x 9 local classes x 45 trials = 3645
trials = 81 positions x 45 trials). So we recover the true (row, col) label
for every trial and pool all 9 groups into one dataset per (session, region)
instead of training 9 separate small models.

Output: one .npz per (session, region) (or per (session, region, buffer_ms)
when --buffer-ms > 0 -- see cache_filename() below), int8 spikes (values are
0/1/2, so int8 is lossless and keeps the cache small).
    spikes:     (n_trials, n_neurons, 250 + 2*buffer_ms)
    row_labels: (n_trials,)  int, 0..8 -- Gabor grid row
    col_labels: (n_trials,)  int, 0..8 -- Gabor grid column
    session_id, region: stored as scalar strings for provenance
    t0_ms: time (ms since stimulus onset) that spikes[..., 0] represents --
      0.0 when buffer_ms=0, else -buffer_ms (see src/data.py's
      SessionData.t0_ms docstring)
"""
import argparse
import os

import numpy as np

RAW_ROOT = os.path.expanduser("~/bigdata/Optimization_problem/Split_Merge/Gabors")
TRIAL_START = 250  # start of the "current_stim" third in the raw 750-sample [prev|cur|next] axis
TRIAL_LEN = 250
GROUP_STARTS = [(a, b) for a in range(3) for b in range(3)]  # the 9 Initial_Data_{a}_{b} folders


def group_dir_name(a: int, b: int) -> str:
    return f"Initial_Data_{a}_{b}_order_classes"


def cache_filename(session_id: str, region: str, buffer_ms: int) -> str:
    suffix = f"_buf{buffer_ms}" if buffer_ms else ""
    return f"{session_id}_{region}{suffix}.npz"


def load_raw_group(session_id: str, region: str, a: int, b: int) -> np.lib.npyio.NpzFile:
    path = os.path.join(RAW_ROOT, session_id, region, group_dir_name(a, b), "Data.npz")
    if not os.path.exists(path):
        raise FileNotFoundError(f"No raw Data.npz for session={session_id} region={region} group=({a},{b}) at {path}")
    return np.load(path, allow_pickle=True)


def build_cache(session_id: str, region: str, out_dir: str, buffer_ms: int = 0) -> str:
    assert 0 <= buffer_ms <= 250, f"buffer_ms={buffer_ms} must be in [0, 250] (previous_stim/next_stim are each only 250 samples)"
    current_slice = slice(TRIAL_START - buffer_ms, TRIAL_START + TRIAL_LEN + buffer_ms)
    expected_bins = TRIAL_LEN + 2 * buffer_ms
    all_spikes = []
    all_rows = []
    all_cols = []
    n_neurons = None

    for a, b in GROUP_STARTS:
        raw = load_raw_group(session_id, region, a, b)
        data = raw["data"]  # (9 local classes, 45 trials/class, n_neurons, 750)
        n_local_classes, n_trials_per_class, group_n_neurons, n_bins = data.shape
        assert n_local_classes == 9, f"group ({a},{b}): expected 9 local classes, got {n_local_classes}"
        assert n_bins == 750, f"group ({a},{b}): expected 750 time samples (prev|cur|next), got {n_bins}"

        if n_neurons is None:
            n_neurons = group_n_neurons
        elif group_n_neurons != n_neurons:
            raise ValueError(
                f"session={session_id} region={region}: neuron count mismatch across groups "
                f"(group (0,0)-derived n_neurons={n_neurons}, group ({a},{b}) has {group_n_neurons}). "
                "Groups are supposed to be the same session/region, so this should never differ."
            )

        # Cast to int8 immediately (values are 0/1/2 spike counts) rather than
        # carrying the much larger raw float array through the whole loop --
        # high-neuron-count regions (e.g. HVA, up to ~337 neurons) can OOM
        # otherwise, since `data` is loaded once per group at full (9, 45,
        # n_neurons, 750) float size regardless.
        current = data[:, :, :, current_slice].astype(np.int8)  # (9, 45, n_neurons, expected_bins)
        del data, raw

        for k in range(9):  # local class k = 3*i + j
            i, j = divmod(k, 3)
            row = a + 3 * i
            col = b + 3 * j
            trials = current[k]  # (45, n_neurons, expected_bins)
            all_spikes.append(trials)
            all_rows.append(np.full(n_trials_per_class, row, dtype=np.int64))
            all_cols.append(np.full(n_trials_per_class, col, dtype=np.int64))

    spikes = np.concatenate(all_spikes, axis=0)  # (n_total_trials, n_neurons, expected_bins) int8
    row_labels = np.concatenate(all_rows, axis=0)
    col_labels = np.concatenate(all_cols, axis=0)
    assert spikes.shape[-1] == expected_bins, f"expected {expected_bins} time bins (250 + 2*{buffer_ms}), got {spikes.shape[-1]}"

    n_total = spikes.shape[0]
    expected_total = len(GROUP_STARTS) * 9 * n_trials_per_class
    assert n_total == expected_total, f"expected {expected_total} pooled trials, got {n_total}"
    # every (row, col) grid cell should appear exactly once with n_trials_per_class trials
    combined = row_labels * 9 + col_labels
    counts = np.bincount(combined, minlength=81)
    assert (counts == n_trials_per_class).all(), (
        f"expected exactly {n_trials_per_class} trials per (row,col) grid cell (81 cells); "
        f"got counts min={counts.min()} max={counts.max()}"
    )

    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, cache_filename(session_id, region, buffer_ms))
    np.savez_compressed(
        out_path,
        spikes=spikes,
        row_labels=row_labels,
        col_labels=col_labels,
        session_id=session_id,
        region=region,
        n_neurons=n_neurons,
        t0_ms=-float(buffer_ms),
    )
    return out_path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--session", required=True, help="Allen session id, e.g. 763673393")
    p.add_argument("--region", required=True, help="LGd | VISp | HVA | HPF")
    p.add_argument("--out-dir", default=os.path.join(os.path.dirname(__file__), "..", "cache"))
    p.add_argument("--buffer-ms", type=int, default=0,
                    help="ms of real previous_stim/next_stim context to keep on each side of the "
                         "250ms trial (see module docstring's edge-effect-fix note); 0 (default) "
                         "reproduces the original trial-only cache exactly. Writes to a separate "
                         "{session}_{region}_buf{buffer_ms}.npz file, never overwriting the "
                         "buffer_ms=0 cache.")
    args = p.parse_args()

    out_path = build_cache(args.session, args.region, args.out_dir, args.buffer_ms)
    d = np.load(out_path, allow_pickle=True)
    print(f"wrote {out_path}")
    print(f"  spikes {d['spikes'].shape} dtype={d['spikes'].dtype}")
    print(f"  row_labels classes={np.unique(d['row_labels'])}")
    print(f"  col_labels classes={np.unique(d['col_labels'])}")
    print(f"  n_neurons={int(d['n_neurons'])}")
    print(f"  t0_ms={float(d['t0_ms'])} (buffer_ms={args.buffer_ms})")


if __name__ == "__main__":
    main()
