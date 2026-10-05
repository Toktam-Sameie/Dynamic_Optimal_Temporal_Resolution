import os
import sys
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import warnings
import os
BIGDATA = os.environ.get("BIGDATA", os.path.expanduser("~/bigdata"))  # data root

warnings.filterwarnings("ignore")


def diagonal_average_similarity(sim_matrix):
    """
    Average cosine-similarity matrix along diagonals.

    sim_matrix shape: (window_size, window_size)

    Returns
    -------
    lag_similarity : np.ndarray
        Shape: (window_size,)
        lag_similarity[d] = mean similarity between time bins separated by d.
    """
    window_size = sim_matrix.shape[0]
    lag_similarity = np.zeros(window_size)

    for lag in range(window_size):
        lag_similarity[lag] = np.mean(np.diag(sim_matrix, k=lag))

    return lag_similarity


def compute_signal_cosine_similarity_sliding_window(
    data,
    window_size=50,
    step_size=1,
    eps=1e-12,
):
    """
    Signal cosine similarity in sliding windows.

    Parameters
    ----------
    data : np.ndarray
        Shape: (n_classes, n_trials, n_neurons, n_timepoints)

    window_size : int
        Sliding-window length in ms/time bins. Default is 50.

    step_size : int
        Sliding-window step. Default is 1.

    Returns
    -------
    window_centers : np.ndarray
        Center time index of each sliding window.

    signal_similarity : np.ndarray
        Shape: (n_windows, window_size)
        signal_similarity[window, lag] gives cosine similarity averaged
        over classes and all time-bin pairs with that lag.

    signal_similarity_per_class : np.ndarray
        Shape: (n_classes, n_windows, window_size)
    """
    data = np.asarray(data)

    if data.ndim != 4:
        raise ValueError(
            "data must have shape (n_classes, n_trials, n_neurons, n_timepoints). "
            f"Got shape {data.shape}."
        )

    n_classes, n_trials, n_neurons, n_timepoints = data.shape

    if window_size > n_timepoints:
        raise ValueError(
            f"window_size={window_size} is larger than n_timepoints={n_timepoints}."
        )

    # First average over trials of each class.
    # Shape: (n_classes, n_neurons, n_timepoints)
    class_mean = data.mean(axis=1)

    starts = np.arange(0, n_timepoints - window_size + 1, step_size)
    ends = starts + window_size
    window_centers = starts + window_size // 2

    n_windows = len(starts)

    signal_similarity_per_class = np.zeros((n_classes, n_windows, window_size))

    for wi, (start, end) in enumerate(zip(starts, ends)):
        for c in range(n_classes):
            # Shape inside window: (n_neurons, window_size)
            window = class_mean[c, :, start:end]

            # Each time bin is one population vector.
            # Shape for cosine_similarity should be: (window_size, n_neurons)
            time_vectors = window.T

            # Avoid numerical issues if a time bin is all zeros.
            norms = np.linalg.norm(time_vectors, axis=1)
            valid = norms > eps

            sim_matrix = np.zeros((window_size, window_size))
            if np.any(valid):
                sim_valid = cosine_similarity(time_vectors[valid])
                valid_idx = np.where(valid)[0]
                sim_matrix[np.ix_(valid_idx, valid_idx)] = sim_valid

            signal_similarity_per_class[c, wi] = diagonal_average_similarity(sim_matrix)

    signal_similarity = np.mean(signal_similarity_per_class, axis=0)

    return window_centers, signal_similarity, signal_similarity_per_class


# ============================================================
# Script arguments
# ============================================================
print("Arguments passed to the script:", sys.argv)

session_id = int(sys.argv[1])
br = sys.argv[2]
directory_name = sys.argv[3]

# Optional inputs
window_size = int(sys.argv[4]) if len(sys.argv) > 4 else 50
step_size = int(sys.argv[5]) if len(sys.argv) > 5 else 1


# ============================================================
# Load natural-scenes data
# Expected input:
# ../../bigdata/Optimization_problem/Split_Merge/natural_scenes_fixed_neurons/session_id/br/directory_name/Data.npz
#
# If your folder is named natural_scenes instead, change data_root below.
# ============================================================
data_root = BIGDATA + "/Optimization_problem/Split_Merge/natural_scenes_fixed_neurons/"
data_dir = os.path.join(data_root, str(session_id), br, directory_name)
data_path = os.path.join(data_dir, "Data.npz")

if not os.path.exists(data_path):
    # fallback to older non-fixed-neuron folder name
    data_root = BIGDATA + "/Optimization_problem/Split_Merge/natural_scenes/"
    data_dir = os.path.join(data_root, str(session_id), br, directory_name)
    data_path = os.path.join(data_dir, "Data.npz")

loaded = np.load(data_path)
data = loaded["data"]

# Natural scenes generated from previous/current/next stimulus:
# current stimulus starts at index 250 and ends at 500.
# For signal similarity after onset, use current 250 ms.
if data.shape[-1] >= 750:
    data = data[:, :, :, 250:500]


# ============================================================
# Compute signal cosine similarity
# ============================================================
window_centers, signal_similarity, signal_similarity_per_class = (
    compute_signal_cosine_similarity_sliding_window(
        data=data,
        window_size=window_size,
        step_size=step_size,
    )
)


# ============================================================
# Save
# directory_name example: Initial_Data_group_0_classes
# save class/group id from directory name
# ============================================================
save_root = BIGDATA + "/Optimization_problem/Analysis/Neuropixel_Allen/Signal_Cosine_Similarity/natural_scenes/"
save_dir = os.path.join(save_root, str(session_id), br)
os.makedirs(save_dir, exist_ok=True)

parts = directory_name.split("_")
# For Initial_Data_group_0_classes, parts[3] is 0.
class_name = f"group_{parts[3]}" if len(parts) > 3 else directory_name

save_dir = os.path.join(save_dir, class_name)
os.makedirs(save_dir, exist_ok=True)

np.save(os.path.join(save_dir, f"window_centers_{window_size}_ms.npy"), window_centers)
np.save(os.path.join(save_dir, f"Signal_Cosine_Similarity_{window_size}_ms.npy"), signal_similarity)
np.save(os.path.join(save_dir, f"Signal_Cosine_Similarity_per_class_{window_size}_ms.npy"), signal_similarity_per_class)

print("done!")
print("data shape:", data.shape)
print("signal_similarity shape:", signal_similarity.shape)
