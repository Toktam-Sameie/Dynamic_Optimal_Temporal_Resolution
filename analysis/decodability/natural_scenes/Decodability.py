"""
Sliding-window decodability for fixed-neuron natural-scenes spike-train data.

This is adapted from the Gabor decodability script. It classifies natural-scene
stimulus identity across the classes stored in one Data.npz file.

Expected data shape in Data.npz:
    n_classes x n_trials x n_neurons x n_timepoints

Usage:
    python Decodability_spike_trains_natural_scenes.py \
        <session_id> <br> <generated_session_id> <directory_name> <window_size> <iteration_ID>

Example:
    python Decodability_spike_trains_natural_scenes.py 757216464 VISp 0 Initial_Data_group_0_classes 10 0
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
DATA_ROOT = BIGDATA + "/Optimization_problem/Split_Merge/natural_scenes_fixed_neurons"
SAVE_ROOT = BIGDATA + "/Optimization_problem/Analysis/Neuropixel_Allen_natural_scenes/Decodability/Spike_train/"


# -----------------------------------------------------------------------------
# Core analysis
# -----------------------------------------------------------------------------
def compute_sliding_window_f1(
    data,
    window_size=10,
    step_size=1,
    test_size=0.2,
    split_seed=0,
    penalty=None,
    C=1.0,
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


def parse_natural_scene_class_name(directory_name):
    """
    Your natural-scenes generator uses names like Initial_Data_group_0_classes.
    This returns group_0 when possible; otherwise it safely uses the full name.
    """
    parts = directory_name.split("_")
    if len(parts) >= 4 and parts[2] == "group":
        return f"group_{parts[3]}"
    return directory_name


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def main():
    print("Arguments passed to the script:", sys.argv)

    if len(sys.argv) != 6:
        raise SystemExit(
            "Usage: python Decodability_spike_trains_natural_scenes.py "
            "<session_id> <br> <generated_session_id> <directory_name> "
            "<window_size> <iteration_ID>"
        )

    session_id = int(sys.argv[1])
    br = sys.argv[2]
    directory_name = sys.argv[3]
    window_size = int(sys.argv[4])
    iteration_ID = int(sys.argv[5])

    generated_session_name = f"session_{session_id}"

    data_path = os.path.join(
        DATA_ROOT,
        br,
        generated_session_name,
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

    class_name = parse_natural_scene_class_name(directory_name)

    path_to_save = os.path.join(
        SAVE_ROOT,
        br,
        generated_session_name,
        class_name,
        f"{iteration_ID:02d}",
    )
    os.makedirs(path_to_save, exist_ok=True)

    np.save(os.path.join(path_to_save, f"window_centers_{window_size}_ms.npy"), window_centers)
    np.save(os.path.join(path_to_save, f"f1_over_time_{window_size}_ms.npy"), f1_over_time)

    print(f"Saved results to: {path_to_save}")
    print("done!")


if __name__ == "__main__":
    main()
