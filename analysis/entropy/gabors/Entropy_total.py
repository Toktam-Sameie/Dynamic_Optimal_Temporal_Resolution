import os
import sys
import numpy as np
import os
BIGDATA = os.environ.get("BIGDATA", os.path.expanduser("~/bigdata"))  # data root


def sliding_window_spike_data(
    data,
    window_size_ms=25,
    original_resolution_ms=1
):
    """
    Convert 1 ms spike data into sliding-window spike counts.

    Parameters
    ----------
    data : np.ndarray
        Shape: classes × trials × neurons × time

    window_size_ms : int
        Width of the sliding window in ms.

    original_resolution_ms : int
        Usually 1 ms.

    Returns
    -------
    windowed_data : np.ndarray
        Shape: classes × trials × neurons × windows

    window_centers_ms : np.ndarray
        Center time of each sliding window.
    """

    data = np.asarray(data)

    if data.ndim != 4:
        raise ValueError(
            f"Expected data shape classes × trials × neurons × time, "
            f"but got {data.shape}"
        )

    window_size_steps = int(round(window_size_ms / original_resolution_ms))

    if window_size_steps < 1:
        raise ValueError("window_size_ms must be >= original_resolution_ms")

    num_classes, num_trials, num_neurons, num_timepoints = data.shape

    if window_size_steps > num_timepoints:
        raise ValueError(
            f"window_size_ms={window_size_ms} is larger than data time length "
            f"{num_timepoints * original_resolution_ms} ms"
        )

    # Slide by 1 time step, usually 1 ms
    start_indices = np.arange(
        0,
        num_timepoints - window_size_steps + 1
    )

    num_windows = len(start_indices)

    windowed_data = np.zeros(
        (num_classes, num_trials, num_neurons, num_windows),
        dtype=data.dtype
    )

    for w, start in enumerate(start_indices):

        end = start + window_size_steps

        # Sum spikes inside the sliding window
        windowed_data[:, :, :, w] = np.sum(
            data[:, :, :, start:end],
            axis=-1
        )

    window_centers_ms = (
        start_indices + window_size_steps / 2
    ) * original_resolution_ms

    return windowed_data, window_centers_ms


def empirical_entropy(values):
    """
    Compute empirical entropy from discrete spike-count values.
    """

    values = np.asarray(values)

    unique_values, counts = np.unique(values, return_counts=True)

    probabilities = counts / np.sum(counts)

    entropy = -np.sum(probabilities * np.log2(probabilities))

    return entropy


def compute_total_entropy(windowed_data):
    """
    Compute total entropy of spike-count responses across all classes and trials.

    Parameters
    ----------
    windowed_data : np.ndarray
        Shape: classes × trials × neurons × windows

    Returns
    -------
    total_entropy : np.ndarray
        Shape: windows
    """

    num_classes, num_trials, num_neurons, num_windows = windowed_data.shape

    # Pool all trials from all classes together
    # shape: (classes * trials) × neurons × windows
    all_trial_data = windowed_data.reshape(
        num_classes * num_trials,
        num_neurons,
        num_windows
    )

    total_entropy = np.zeros(num_windows)

    for t in range(num_windows):

        neuron_entropies = []

        for n in range(num_neurons):

            # Spike-count responses across all classes and trials
            values = all_trial_data[:, n, t]

            H = empirical_entropy(values)

            neuron_entropies.append(H)

        total_entropy[t] = np.mean(neuron_entropies)

    return total_entropy


def compute_total_entropy_sliding_pipeline(
    data,
    window_size_ms=25,
    original_resolution_ms=1
):
    """
    Full total-entropy pipeline using sliding windows.

    Parameters
    ----------
    data : np.ndarray
        Shape: classes × trials × neurons × time

    window_size_ms : int
        Width of sliding window in ms.

    original_resolution_ms : int
        Usually 1.

    Returns
    -------
    results : dict
        Contains windowed data, window centers, and total entropy.
    """

    windowed_data, window_centers_ms = sliding_window_spike_data(
        data=data,
        window_size_ms=window_size_ms,
        original_resolution_ms=original_resolution_ms
    )

    total_entropy = compute_total_entropy(windowed_data)

    results = {
        "windowed_data": windowed_data,
        "window_centers_ms": window_centers_ms,
        "total_entropy": total_entropy,
        "window_size_ms": window_size_ms,
    }

    return results


################################################################################
# Cluster inputs
################################################################################

print("Arguments passed to the script:", sys.argv, flush=True)

session_id = int(sys.argv[1])
br = sys.argv[2]
directory_name = sys.argv[3]

# Only window size is needed
window_size_ms = int(sys.argv[4])

print("session_id:", session_id, flush=True)
print("brain region:", br, flush=True)
print("directory_name:", directory_name, flush=True)
print("window_size_ms:", window_size_ms, flush=True)


################################################################################
# Load data from Gabors_fixed_neurons
################################################################################

Path = BIGDATA + '/Optimization_problem/Split_Merge/Gabors_fixed_neurons/'

Path = os.path.join(Path, br)
os.makedirs(Path, exist_ok=True)

Path = os.path.join(Path, f"session_{session_id}")
os.makedirs(Path, exist_ok=True)

path_Initial_Data = os.path.join(Path, directory_name)
os.makedirs(path_Initial_Data, exist_ok=True)

data_path = os.path.join(path_Initial_Data, "Data.npz")

if not os.path.exists(data_path):
    raise FileNotFoundError(f"Missing data file: {data_path}")

#loaded = np.load(data_path)
#data = loaded["data"]

#print("Loaded data shape:", data.shape, flush=True)

try:
    loaded = np.load(data_path, allow_pickle=True)
    data = loaded["data"]

except Exception as e:
    print("Could not load file:", data_path, flush=True)
    print("File size:", os.path.getsize(data_path), "bytes", flush=True)
    print("Error:", repr(e), flush=True)
    raise

################################################################################
# Compute total entropy using sliding windows
################################################################################

results = compute_total_entropy_sliding_pipeline(
    data=data,
    window_size_ms=window_size_ms,
    original_resolution_ms=1
)

total_entropy = results["total_entropy"]
window_centers_ms = results["window_centers_ms"]

print("Total entropy shape:", total_entropy.shape, flush=True)
print("Window centers shape:", window_centers_ms.shape, flush=True)


################################################################################
# Save results to Neuropixel_Allen_gabor
################################################################################

Path = BIGDATA + '/Optimization_problem/Analysis/Neuropixel_Allen_gabor/Total_Entropy_sliding_window/'

Path = os.path.join(Path, br)
os.makedirs(Path, exist_ok=True)

Path = os.path.join(Path, f"session_{session_id}")
os.makedirs(Path, exist_ok=True)

parts = directory_name.split("_")

# For directory_name like:
# Initial_Data_0_0_order_classes
start_point = (int(parts[2]), int(parts[3]))

path_to_save = os.path.join(
    Path,
    f'class_{start_point[0]}_{start_point[1]}'
)
os.makedirs(path_to_save, exist_ok=True)

np.save(
    os.path.join(
        path_to_save,
        f"total_entropy_window_{window_size_ms}_ms.npy"
    ),
    total_entropy
)

np.save(
    os.path.join(
        path_to_save,
        f"window_centers_window_{window_size_ms}_ms.npy"
    ),
    window_centers_ms
)

print("Saved total entropy to:", path_to_save, flush=True)
