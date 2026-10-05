"""
Windowed logistic-regression control for the temporal-scale finding -- see
conversation record: "show that no other algorithm, even with similar
decoding accuracy, shows the same [U-shape] finding in its learned
weights." The EXISTING logreg baseline (scripts/train.py's
run_logreg_baseline: features = spikes.sum(axis=2), total spike count per
neuron over the whole trial) cannot be used for this -- it discards time
before the classifier ever sees the data, so "its weights show no temporal
structure" would be trivially true and prove nothing. This script instead
gives logistic regression genuine per-time information, mirroring
scripts/plot_windowed_attention_width.py's exact setup (same 9 sessions,
same +/-125ms window, same buf250 buffered domain so no query near the
trial edges is truncated) so the result is a fair, comparable control.

Method: for each query time t (subsampled every --query-stride-ms), fit a
FRESH multinomial logistic regression using only spikes in the window
[t-125, t+125)ms, binned into --bin-ms-wide bins and flattened to
(neuron x window_bin) features. Unlike a neural net, a linear model's
weight IS its sensitivity -- no perturbation/gradient method needed: read
attention-vs-lag's analog directly off clf.coef_ (shape
(n_classes, n_neurons, n_window_bins) after reshaping), as
importance(lag) = mean over classes and neurons of |coef|. Also records
test accuracy at each window, so "does the model even carry decodable
information there" can be checked alongside "what does the weight shape
look like."

Output per session: results/logreg_windowed/<session>_HVA_logreg_windowed.npz
  query_times, bin_centers (lag in ms), importance (n_query, n_lag_bins),
  width_per_query (weighted mean |lag| per query), acc_per_query

Usage:
    python scripts/logreg_windowed_temporal_scale.py --session 763673393 --region HVA
"""
import argparse
import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from data import SessionData
from splits import stratified_trial_split

HERE = os.path.dirname(__file__)
WINDOW_RADIUS_MS = 125.0
DISPLAY_LO_MS, DISPLAY_HI_MS = 0.0, 250.0


def bin_spikes(spikes_window: np.ndarray, bin_ms: int) -> np.ndarray:
    """spikes_window: (n_trials, n_neurons, n_time_ms) -> (n_trials, n_neurons, n_bins),
    summing consecutive bin_ms-wide chunks. n_time_ms must be a multiple of bin_ms."""
    n_trials, n_neurons, n_time = spikes_window.shape
    n_bins = n_time // bin_ms
    return spikes_window[:, :, : n_bins * bin_ms].reshape(n_trials, n_neurons, n_bins, bin_ms).sum(axis=-1)


def main(args):
    cache_suffix = f"_buf{args.buffer_ms}" if args.buffer_ms else ""
    cache_path = os.path.join(HERE, "..", "cache", f"{args.session}_{args.region}{cache_suffix}.npz")
    d = SessionData.load(cache_path)
    n_classes = d.n_row_classes * d.n_col_classes
    labels = d.combined_labels()
    print(f"loaded {cache_path}: {d.spikes.shape}, t0_ms={d.t0_ms}")

    splits = stratified_trial_split(labels, seed=args.seed, val_frac=args.val_frac, test_frac=args.test_frac)

    query_times = np.arange(DISPLAY_LO_MS, DISPLAY_HI_MS, args.query_stride_ms)
    bin_centers = np.arange(-WINDOW_RADIUS_MS + args.bin_ms / 2, WINDOW_RADIUS_MS, args.bin_ms)
    n_lag_bins = len(bin_centers)

    importance = np.zeros((len(query_times), n_lag_bins))
    acc_per_query = np.zeros(len(query_times))

    for qi, qt in enumerate(query_times):
        lo_idx = int(round(qt - WINDOW_RADIUS_MS - d.t0_ms))
        hi_idx = lo_idx + int(round(2 * WINDOW_RADIUS_MS))
        window = d.spikes[:, :, lo_idx:hi_idx].astype(np.float32)  # (n_trials, n_neurons, 250ms)
        X = bin_spikes(window, args.bin_ms).reshape(window.shape[0], -1)  # (n_trials, n_neurons*n_lag_bins)

        clf = LogisticRegression(max_iter=args.max_iter, C=args.C, multi_class="multinomial")
        clf.fit(X[splits.train], labels[splits.train])
        acc = float((clf.predict(X[splits.test]) == labels[splits.test]).mean())
        acc_per_query[qi] = acc

        coef = clf.coef_.reshape(n_classes, d.n_neurons, n_lag_bins)  # (n_classes, n_neurons, n_lag_bins)
        importance[qi] = np.mean(np.abs(coef), axis=(0, 1))

        print(f"  query_t={qt:.0f}ms  test_acc={acc:.4f}  (chance={1/n_classes:.4f})")

    # width per query = weighted mean |lag|, weighted by importance (already >=0, mean |coef|)
    width_per_query = np.zeros(len(query_times))
    for qi in range(len(query_times)):
        w = importance[qi]
        width_per_query[qi] = float(np.sum(w * np.abs(bin_centers)) / np.sum(w)) if w.sum() > 0 else float("nan")

    out_dir = os.path.join(HERE, "..", "results", "logreg_windowed")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{args.session}_{args.region}_logreg_windowed.npz")
    np.savez(
        out_path,
        query_times=query_times, bin_centers=bin_centers, importance=importance,
        width_per_query=width_per_query, acc_per_query=acc_per_query,
        n_classes=n_classes, n_neurons=d.n_neurons,
    )
    print(f"saved -> {out_path}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--session", required=True)
    p.add_argument("--region", required=True)
    p.add_argument("--buffer-ms", type=int, default=250)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--test-frac", type=float, default=0.15)
    p.add_argument("--bin-ms", type=int, default=10)
    p.add_argument("--query-stride-ms", type=int, default=25)
    p.add_argument("--max-iter", type=int, default=2000)
    p.add_argument("--C", type=float, default=1.0)
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
