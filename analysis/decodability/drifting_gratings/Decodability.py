"""
Sliding-window decodability for fixed-neuron drifting-gratings spike-train data.

This is adapted from the Gabor decodability script. For drifting gratings, each
job classifies orientation within one temporal frequency and one orientation
classification problem.

Expected data shape in Data.npz:
    4_orientations x n_trials x n_neurons x n_timepoints

Expected input data path:
    DATA_ROOT / BR / generated_session_name / interval_minus250_500 /
        frequency_<frequency> / Initial_Data_class_<class_id> / Data.npz

Usage:
    python Decodability_spike_trains_drifting_gratings.py \
        <session_id> <BR> <generated_session_id> <frequency> <class_id> <window_size> <iteration_ID>

Examples:
    python Decodability_spike_trains_drifting_gratings.py 757216464 VISp 0 1 0 10 0
    python Decodability_spike_trains_drifting_gratings.py 757216464 VISp 0 8 1 50 3

Notes:
    The script resolves generated_session_name robustly:
        1. <session_id>_generated_session_<generated_session_id>
        2. session_<generated_session_id>
        3. <session_id>        only for generated_session_id == 0
"""

import os
import sys
import warnings

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import os
BIGDATA = os.environ.get("BIGDATA", os.path.expanduser("~/bigdata"))  # data root

warnings.filterwarnings("ignore")


# -----------------------------------------------------------------------------
# Paths
# -----------------------------------------------------------------------------
DATA_ROOT = BIGDATA + "/Optimization_problem/Split_Merge/drifting_gratings_fixed_neurons/"
SAVE_ROOT = BIGDATA + "/Optimization_problem/Analysis/Neuropixel_Allen_drifting_gratings/Decodability/Spike_train/"
INTERVAL_NAME = "interval_minus250_500"


# -----------------------------------------------------------------------------
# Core analysis
# -----------------------------------------------------------------------------
def compute_sliding_window_f1(
    data,
    window_size=10,
    step_size=1,
    test_size=0.2,
    split_seed=0,
    penalty="l2",
    C=0.1,
    max_iter=1000,
):
    """Compute macro-F1 over sliding windows of spike trains."""
    data = np.asarray(data)

    if data.ndim != 4:
        raise ValueError(
            "data must have shape (n_classes, n_trials, n_neurons, n_timepoints). "
            f"Got shape {data.shape}."
        )

    num_classes, num_trials, num_neurons, num_timepoints = data.shape

    if window_size > num_timepoints:
        raise ValueError(
            f"window_size={window_size} is larger than num_timepoints={num_timepoints}."
        )

    starts = np.arange(0, num_timepoints - window_size + 1, step_size)
    ends = starts + window_size
    window_centers = starts + window_size // 2

    y = np.repeat(np.arange(num_classes), num_trials)
    f1_over_time = np.zeros(len(starts), dtype=float)

    for wi, (start, end) in enumerate(zip(starts, ends)):
        x_window = data[:, :, :, start:end]
        X = x_window.reshape(num_classes * num_trials, num_neurons * window_size)

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            stratify=y,
            random_state=split_seed,
        )

        clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                penalty=penalty,
                C=C,
                max_iter=max_iter,
                solver="lbfgs",
                multi_class="multinomial",
                random_state=split_seed,
            ),
        )

        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        f1_over_time[wi] = f1_score(y_test, y_pred, average="macro")

    return window_centers, f1_over_time


def resolve_generated_session_path(session_id, BR, generated_session_id):
    """Find the generated-session folder produced by the data generator."""
    br_root = os.path.join(DATA_ROOT, BR)

    candidates = [
        f"{session_id}_generated_session_{generated_session_id}",
        f"session_{generated_session_id}",
    ]

    if generated_session_id == 0:
        candidates.append(str(session_id))

    for name in candidates:
        path = os.path.join(br_root, name)
        if os.path.isdir(path):
            return name, path

    raise FileNotFoundError(
        "Could not find generated-session folder. Tried:\n"
        + "\n".join(os.path.join(br_root, name) for name in candidates)
    )


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def main():
    print("Arguments passed to the script:", sys.argv)

    session_id = int(sys.argv[1])
    BR = sys.argv[2]
    frequency = int(float(sys.argv[3]))
    directory_name = sys.argv[4]
    window_size = int(sys.argv[5])
    iteration_ID = int(sys.argv[6])

    #generated_session_name, generated_session_path = resolve_generated_session_path(
    #    session_id=session_id,
    #    BR=BR,
    #    generated_session_id=generated_session_id,
    #)

    data_path = os.path.join(
        DATA_ROOT,
        BR,
        f'session_{session_id}',
        INTERVAL_NAME,
        f"frequency_{frequency}",
        directory_name,
        "Data.npz",
    )

    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Could not find data file: {data_path}")

    loaded = np.load(data_path)
    data = loaded["data"]

    window_centers, f1_over_time = compute_sliding_window_f1(
        data,
        window_size=window_size,
        step_size=1,
        test_size=0.2,
        split_seed=iteration_ID * 100 + 42,
        penalty="l2",
    )
    parts = directory_name.split("_")
    ci = int(parts[3])


    path_to_save = os.path.join(
        SAVE_ROOT,
        BR,
	f'session_{session_id}',
        INTERVAL_NAME,
        f"frequency_{frequency}",
        f"class_{ci}",
        f"{iteration_ID:02d}",
    )
    os.makedirs(path_to_save, exist_ok=True)

    np.save(os.path.join(path_to_save, f"window_centers_{window_size}_ms.npy"), window_centers)
    np.save(os.path.join(path_to_save, f"f1_over_time_{window_size}_ms.npy"), f1_over_time)

    print(f"Saved results to: {path_to_save}")
    print("done!")


if __name__ == "__main__":
    main()
