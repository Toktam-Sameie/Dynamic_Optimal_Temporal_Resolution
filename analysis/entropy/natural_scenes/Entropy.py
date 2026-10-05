"""
Total entropy for fixed-neuron natural-scenes spike-train data.

This is adapted from the Gabor Entropy.py script, but computes only total entropy.
No signal/noise entropy decomposition is computed.

Expected data shape in Data.npz:
    n_classes x n_trials x n_neurons x n_timepoints

Usage:
    python Entropy_total_natural_scenes.py \
        <session_id> <br> <generated_session_id> <directory_name> <bin_size_ms>

Example:
    python Entropy_total_natural_scenes.py 757216464 VISp 0 Initial_Data_group_0_classes 10
"""

import os
import sys
import numpy as np
import os
BIGDATA = os.environ.get("BIGDATA", os.path.expanduser("~/bigdata"))  # data root


DATA_ROOT = BIGDATA + "/Optimization_problem/Split_Merge/natural_scenes_fixed_neurons"
SAVE_ROOT = BIGDATA + "/Optimization_problem/Analysis/Neuropixel_Allen_natural_scenes/Entropy_Total/"


def bin_spike_data(data, bin_size_ms, original_resolution_ms=1, trim=True):
    """Bin 1 ms spike-count data into larger time bins."""
    data = np.asarray(data)

    if data.ndim != 4:
        raise ValueError(
            "data must have shape (n_classes, n_trials, n_neurons, n_timepoints). "
            f"Got shape {data.shape}."
        )

    bin_size_steps = int(bin_size_ms / original_resolution_ms)
    if bin_size_steps <= 0:
        raise ValueError("bin_size_ms must be positive.")

    n_classes, n_trials, n_neurons, n_timepoints = data.shape
    n_bins = n_timepoints // bin_size_steps
    usable_timepoints = n_bins * bin_size_steps

    if usable_timepoints != n_timepoints:
        if trim:
            data = data[:, :, :, :usable_timepoints]
        else:
            raise ValueError(
                f"Time dimension {n_timepoints} is not divisible by bin size "
                f"{bin_size_steps}. Use trim=True or choose another bin size."
            )

    binned_data = data.reshape(
        n_classes,
        n_trials,
        n_neurons,
        n_bins,
        bin_size_steps,
    ).sum(axis=-1)

    bin_edges_ms = np.arange(n_bins + 1) * bin_size_ms
    return binned_data, bin_edges_ms


def empirical_entropy(values):
    """Empirical discrete entropy in bits."""
    _, counts = np.unique(values, return_counts=True)
    probabilities = counts / np.sum(counts)
    return -np.sum(probabilities * np.log2(probabilities))


def compute_total_entropy(binned_data):
    """
    Compute total entropy of spike counts across all samples.

    For each time bin and neuron, this pools values across all classes and trials,
    computes empirical entropy, then averages over neurons.

    Parameters
    ----------
    binned_data : np.ndarray
        Shape: n_classes x n_trials x n_neurons x n_bins

    Returns
    -------
    total_entropy : np.ndarray
        Shape: n_bins
    """
    binned_data = np.asarray(binned_data)
    n_classes, n_trials, n_neurons, n_bins = binned_data.shape

    total_entropy = np.zeros(n_bins, dtype=float)

    for t in range(n_bins):
        neuron_entropies = []
        for n in range(n_neurons):
            values = binned_data[:, :, n, t].reshape(-1)
            neuron_entropies.append(empirical_entropy(values))
        total_entropy[t] = np.mean(neuron_entropies)

    return total_entropy


def compute_total_entropy_pipeline(data, bin_size_ms, original_resolution_ms=1):
    binned_data, bin_edges_ms = bin_spike_data(
        data=data,
        bin_size_ms=bin_size_ms,
        original_resolution_ms=original_resolution_ms,
        trim=True,
    )
    total_entropy = compute_total_entropy(binned_data)

    return {
        "bin_edges_ms": bin_edges_ms,
        "total_entropy": total_entropy,
    }


def parse_natural_scene_class_name(directory_name):
    parts = directory_name.split("_")
    if len(parts) >= 4 and parts[2] == "group":
        return f"group_{parts[3]}"
    return directory_name


def main():
    print("Arguments passed to the script:", sys.argv)

    if len(sys.argv) != 5:
        raise SystemExit(
            "Usage: python Entropy_total_natural_scenes.py "
            "<session_id> <br> <generated_session_id> <directory_name> <bin_size_ms>"
        )

    session_id = int(sys.argv[1])
    br = sys.argv[2]
    directory_name = sys.argv[3]
    bin_size_ms = int(sys.argv[4])

    generated_session_name = f"session_{generated_session_id}"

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

    results = compute_total_entropy_pipeline(
        data=data,
        bin_size_ms=bin_size_ms,
        original_resolution_ms=1,
    )

    class_name = parse_natural_scene_class_name(directory_name)

    path_to_save = os.path.join(
        SAVE_ROOT,
        str(session_id),
        br,
        generated_session_name,
        class_name,
    )
    os.makedirs(path_to_save, exist_ok=True)

    np.save(os.path.join(path_to_save, f"Total_Entropy_{bin_size_ms}_ms.npy"), results["total_entropy"])
    np.save(os.path.join(path_to_save, f"bin_edges_{bin_size_ms}_ms.npy"), results["bin_edges_ms"])

    print(f"Saved results to: {path_to_save}")
    print("done!")


if __name__ == "__main__":
    main()
