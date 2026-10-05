"""
Total entropy for fixed-neuron drifting-gratings spike-train data.

This is adapted from the Gabor Entropy.py script, but computes only total entropy.
No signal/noise entropy decomposition is computed.

For drifting gratings, each job runs one temporal frequency and one orientation
classification problem separately.

Expected data shape in Data.npz:
    4_orientations x n_trials x n_neurons x n_timepoints

Expected input data path:
    DATA_ROOT / BR / generated_session_name / interval_minus250_500 /
        frequency_<frequency> / Initial_Data_class_<class_id> / Data.npz

Usage:
    python Entropy_total_drifting_gratings.py \
        <session_id> <BR> <generated_session_id> <frequency> <class_id> <bin_size_ms>

Example:
    python Entropy_total_drifting_gratings.py 757216464 VISp 0 8 1 10
"""

import os
import sys
import numpy as np
import os
BIGDATA = os.environ.get("BIGDATA", os.path.expanduser("~/bigdata"))  # data root


DATA_ROOT = BIGDATA + "/Optimization_problem/drifting_gratings_fixed_neurons_extended"
SAVE_ROOT = BIGDATA + "/Optimization_problem/Analysis/Neuropixel_Allen/Entropy/Total/drifting_gratings_fixed_neurons_extended"
INTERVAL_NAME = "interval_minus250_500"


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


def main():
    print("Arguments passed to the script:", sys.argv)

    if len(sys.argv) != 7:
        raise SystemExit(
            "Usage: python Entropy_total_drifting_gratings.py "
            "<session_id> <BR> <generated_session_id> <frequency> <class_id> <bin_size_ms>"
        )

    session_id = int(sys.argv[1])
    BR = sys.argv[2]
    generated_session_id = int(sys.argv[3])
    frequency = int(float(sys.argv[4]))
    class_id = int(sys.argv[5])
    bin_size_ms = int(sys.argv[6])

    generated_session_name, generated_session_path = resolve_generated_session_path(
        session_id=session_id,
        BR=BR,
        generated_session_id=generated_session_id,
    )

    data_path = os.path.join(
        generated_session_path,
        INTERVAL_NAME,
        f"frequency_{frequency}",
        f"Initial_Data_class_{class_id}",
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

    path_to_save = os.path.join(
        SAVE_ROOT,
        str(session_id),
        BR,
        generated_session_name,
        INTERVAL_NAME,
        f"frequency_{frequency}",
        f"class_{class_id}",
    )
    os.makedirs(path_to_save, exist_ok=True)

    np.save(os.path.join(path_to_save, f"Total_Entropy_{bin_size_ms}_ms.npy"), results["total_entropy"])
    np.save(os.path.join(path_to_save, f"bin_edges_{bin_size_ms}_ms.npy"), results["bin_edges_ms"])

    print(f"Saved results to: {path_to_save}")
    print("done!")


if __name__ == "__main__":
    main()
