"""Shared functions for integration_split.entropy_utils (deduplicated from the original scripts)."""
import numpy as np


def bin_spike_data(data, bin_size_ms, original_resolution_ms=1, trim=True):
    
    bin_size_steps = int(bin_size_ms / original_resolution_ms)
    
    num_classes, num_trials, num_neurons, num_timepoints = data.shape

    num_bins = num_timepoints // bin_size_steps
    usable_timepoints = num_bins * bin_size_steps

    if usable_timepoints != num_timepoints:
        if trim:
            data = data[:, :, :, :usable_timepoints]
        else:
            raise ValueError(
                f"Time dimension {num_timepoints} is not divisible by bin size "
                f"{bin_size_steps}. Use trim=True or choose another bin size."
            )
            
    # Reshape time into: num_bins × bin_size_steps
    reshaped = data.reshape(
        num_classes,
        num_trials,
        num_neurons,
        num_bins,
        bin_size_steps
    )

    # Sum within each bin
    binned_data = reshaped.sum(axis=-1)

    bin_edges_ms = np.arange(num_bins + 1) * bin_size_ms

    return binned_data, bin_edges_ms


def empirical_entropy(values):
    
    unique_values, counts = np.unique(values, return_counts=True)

    probabilities = counts / np.sum(counts)

    entropy = -np.sum(probabilities * np.log2(probabilities))

    return entropy


def compute_noise_entropy(binned_data, return_per_class=True):
    """
    Compute within-class trial-to-trial entropy.

    Parameters
    ----------
    binned_data : np.ndarray
        Shape: classes × trials × neurons × bins

    return_per_class : bool
        If True, return entropy for each class separately.
        If False, return average across classes.

    Returns
    -------
    noise_entropy : np.ndarray
        If return_per_class=True:
            shape = classes × bins

        If return_per_class=False:
            shape = bins
    """

    num_classes, num_trials, num_neurons, num_bins = binned_data.shape

    noise_entropy_per_class = np.zeros((num_classes, num_bins))

    for c in range(num_classes):
        for t in range(num_bins):

            neuron_entropies = []

            for n in range(num_neurons):

                # Spike counts across trials for one class, one neuron, one bin
                values = binned_data[c, :, n, t]

                H = empirical_entropy(values)

                neuron_entropies.append(H)

            noise_entropy_per_class[c, t] = np.mean(neuron_entropies)

    if return_per_class:
        return noise_entropy_per_class
    else:
        return np.mean(noise_entropy_per_class, axis=0)


def compute_signal_entropy(binned_data, round_decimals=2):
    """
    Compute entropy of class-mean responses across classes.

    Parameters
    ----------
    binned_data : np.ndarray
        Shape: classes × trials × neurons × bins

    round_decimals : int
        Number of decimals used to discretize class-mean spike counts.

    Returns
    -------
    signal_entropy : np.ndarray
        Shape: bins
    """

    num_classes, num_trials, num_neurons, num_bins = binned_data.shape

    # Average across trials
    # shape: classes × neurons × bins
    class_mean_data = np.mean(binned_data, axis=1)

    # Discretize fractional class means
    class_mean_data = np.round(class_mean_data, decimals=round_decimals)

    signal_entropy = np.zeros(num_bins)

    for t in range(num_bins):

        neuron_entropies = []

        for n in range(num_neurons):

            # Class-mean spike counts across classes
            values = class_mean_data[:, n, t]

            H = empirical_entropy(values)

            neuron_entropies.append(H)

        signal_entropy[t] = np.mean(neuron_entropies)

    return signal_entropy


def compute_signal_noise_entropy(
    data,
    bin_size_ms,
    original_resolution_ms=1,
    round_decimals=2
):
    """
    Full entropy pipeline.

    Parameters
    ----------
    data : np.ndarray
        Shape: classes × trials × neurons × time
        Original data should be at 1 ms resolution.

    bin_size_ms : int
        Desired bin size in ms.

    original_resolution_ms : int
        Usually 1.

    round_decimals : int
        Rounding precision for signal entropy.

    Returns
    -------
    results : dict
        Contains binned data, bin edges, signal entropy, noise entropy.
    """

    binned_data, bin_edges_ms = bin_spike_data(
        data=data,
        bin_size_ms=bin_size_ms,
        original_resolution_ms=original_resolution_ms,
        trim=True
    )

    noise_entropy_per_class = compute_noise_entropy(
        binned_data,
        return_per_class=True
    )

    noise_entropy_mean = np.mean(noise_entropy_per_class, axis=0)

    signal_entropy = compute_signal_entropy(
        binned_data,
        round_decimals=round_decimals
    )

    results = {
        "binned_data": binned_data,
        "bin_edges_ms": bin_edges_ms,
        "signal_entropy": signal_entropy,
        "noise_entropy_per_class": noise_entropy_per_class,
        "noise_entropy_mean": noise_entropy_mean,
    }

    return results


def compute_total_entropy(binned_data):
    """
    Compute total entropy of spike-count responses across all classes and trials.

    Parameters
    ----------
    binned_data : np.ndarray
        Shape: classes × trials × neurons × bins

    Returns
    -------
    total_entropy : np.ndarray
        Shape: bins
    """

    num_classes, num_trials, num_neurons, num_bins = binned_data.shape

    # Pool all trials from all classes together
    # shape: (classes * trials) × neurons × bins
    all_trial_data = binned_data.reshape(
        num_classes * num_trials,
        num_neurons,
        num_bins
    )

    total_entropy = np.zeros(num_bins)

    for t in range(num_bins):

        neuron_entropies = []

        for n in range(num_neurons):

            # Spike-count responses across all classes and trials
            values = all_trial_data[:, n, t]

            H = empirical_entropy(values)

            neuron_entropies.append(H)

        total_entropy[t] = np.mean(neuron_entropies)

    return total_entropy


def compute_total_entropy_pipeline(
    data,
    bin_size_ms,
    original_resolution_ms=1
):
    """
    Full total-entropy pipeline for spike-count data.

    Parameters
    ----------
    data : np.ndarray
        Shape: classes × trials × neurons × time
        Original data should be at 1 ms resolution.

    bin_size_ms : int
        Desired bin size in ms.

    original_resolution_ms : int
        Usually 1.

    Returns
    -------
    results : dict
        Contains binned data, bin edges, and total entropy.
    """

    binned_data, bin_edges_ms = bin_spike_data(
        data=data,
        bin_size_ms=bin_size_ms,
        original_resolution_ms=original_resolution_ms,
        trim=True
    )

    total_entropy = compute_total_entropy(binned_data)

    results = {
        "binned_data": binned_data,
        "bin_edges_ms": bin_edges_ms,
        "total_entropy": total_entropy,
    }

    return results


def empirical_entropy_discrete(discrete_values):
    """
    Compute entropy from discrete values.

    H = -sum p(x) log2 p(x)
    """

    discrete_values = np.asarray(discrete_values)

    if len(discrete_values) == 0:
        return np.nan

    unique_values, counts = np.unique(discrete_values, return_counts=True)

    probabilities = counts / np.sum(counts)

    entropy = -np.sum(probabilities * np.log2(probabilities))

    return entropy


def bin_calcium_data(
    data,
    bin_size_ms,
    original_resolution_ms=1,
    aggregation="mean",
    trim=True
):

    data = np.asarray(data)

    if data.ndim != 4:
        raise ValueError("data must have shape: classes × trials × neurons × time")

    bin_size_steps = int(round(bin_size_ms / original_resolution_ms))

    if bin_size_steps < 1:
        raise ValueError("bin_size_ms must be >= original_resolution_ms")

    num_classes, num_trials, num_neurons, num_timepoints = data.shape

    num_bins = num_timepoints // bin_size_steps
    usable_timepoints = num_bins * bin_size_steps

    if usable_timepoints != num_timepoints:
        if trim:
            data = data[:, :, :, :usable_timepoints]
        else:
            raise ValueError(
                f"time dimension {num_timepoints} is not divisible by "
                f"bin_size_steps={bin_size_steps}."
            )

    reshaped = data.reshape(
        num_classes,
        num_trials,
        num_neurons,
        num_bins,
        bin_size_steps
    )

    if aggregation == "mean":
        binned_data = np.nanmean(reshaped, axis=-1)
    elif aggregation == "sum":
        binned_data = np.nansum(reshaped, axis=-1)
    elif aggregation == "max":
        binned_data = np.nanmax(reshaped, axis=-1)
    else:
        raise ValueError("aggregation must be one of: 'mean', 'sum', 'max'")


    bin_edges_ms = np.arange(num_bins + 1) * bin_size_ms

    return binned_data, bin_edges_ms


def make_fixed_width_edges(
    reference_values,
    num_bins,
    low_percentile=1,
    high_percentile=99
):
    """
    Create fixed-width bin edges from a reference distribution.

    Uses percentile limits to reduce the effect of extreme outliers.
    """

    reference_values = np.asarray(reference_values)
    reference_values = reference_values[~np.isnan(reference_values)]

    if len(reference_values) == 0:
        return None, None, None

    low = np.nanpercentile(reference_values, low_percentile)
    high = np.nanpercentile(reference_values, high_percentile)

    if low == high:
        return None, None, None

    edges = np.linspace(low, high, num_bins + 1)

    return edges, low, high


def compute_total_entropy_calcium_fixed_width_bins(
    binned_data,
    num_total_bins=6,
    low_percentile=1,
    high_percentile=99
):
    """
    Compute total entropy using fixed-width bins for 2-photon calcium data.

    Total entropy:
        entropy across all individual trial responses pooled across classes.

    binned_data shape:
        classes × trials × neurons × bins

    Output:
        total_entropy shape = bins
    """

    num_classes, num_trials, num_neurons, num_bins = binned_data.shape

    # Pool classes and trials together
    # shape: (classes * trials) × neurons × bins
    all_trial_data = binned_data.reshape(
        num_classes * num_trials,
        num_neurons,
        num_bins
    )

    total_entropy_sum = np.zeros(num_bins)
    valid_neuron_count = np.zeros(num_bins)

    for n in range(num_neurons):

        # Full history of this neuron across all classes, trials, and time bins
        reference_values = all_trial_data[:, n, :].ravel()

        edges, low, high = make_fixed_width_edges(
            reference_values,
            num_bins=num_total_bins,
            low_percentile=low_percentile,
            high_percentile=high_percentile
        )

        if edges is None:
            continue

        for t in range(num_bins):

            # All trial responses across all classes at this neuron and time bin
            values = all_trial_data[:, n, t]
            values = values[~np.isnan(values)]

            if len(values) == 0:
                continue

            # Clip extreme values to the fixed percentile range
            values = np.clip(values, low, high)

            discrete_values = np.digitize(values, edges[1:-1])

            H = empirical_entropy_discrete(discrete_values)

            total_entropy_sum[t] += H
            valid_neuron_count[t] += 1

    total_entropy = total_entropy_sum / valid_neuron_count
    total_entropy[valid_neuron_count == 0] = np.nan

    return total_entropy


def compute_total_entropy_calcium(
    data,
    bin_size_ms,
    original_resolution_ms=1,
    aggregation="mean",
    expected_num_classes=8
):

    binned_data, bin_edges_ms = bin_calcium_data(
        data=data,
        bin_size_ms=bin_size_ms,
        original_resolution_ms=original_resolution_ms,
        aggregation=aggregation,
        trim=True
    )

    total_entropy = compute_total_entropy_calcium_fixed_width_bins(
        binned_data=binned_data)

    results = {
        "total_entropy": total_entropy
    }
    return results
