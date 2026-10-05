import numpy as np
import matplotlib.pyplot as plt
import sys
import warnings
import pickle
import os
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../..')))
from integration_split.entropy_utils import (
    bin_spike_data,
    empirical_entropy,
    compute_signal_entropy,
    bin_calcium_data,
    empirical_entropy_discrete,
    make_fixed_width_edges,
    compute_total_entropy_calcium_fixed_width_bins,
    compute_total_entropy_calcium,
)
import os
BIGDATA = os.environ.get("BIGDATA", os.path.expanduser("~/bigdata"))  # data root
warnings.filterwarnings("ignore")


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
    
    


def discretize_quantile(values, num_discrete_bins=5):
    """
    Convert continuous calcium values into discrete labels using quantiles.

    Parameters
    ----------
    values : np.ndarray
        1D array.

    num_discrete_bins : int
        Number of discrete states.

    Returns
    -------
    discrete_values : np.ndarray
        Integer labels.
    """

    values = np.asarray(values)

    values = values[~np.isnan(values)]

    if len(values) == 0:
        return np.array([], dtype=int)

    if np.all(values == values[0]):
        return np.zeros_like(values, dtype=int)

    edges = np.quantile(values, np.linspace(0, 1, num_discrete_bins + 1))
    edges = np.unique(edges)

    if len(edges) <= 2:
        return np.zeros_like(values, dtype=int)

    discrete_values = np.digitize(values, edges[1:-1])

    return discrete_values


def compute_noise_entropy_calcium(
    binned_data,
    num_discrete_bins=5,
    expected_num_classes=8
):
    """
    Compute within-class noise entropy for calcium imaging data.

    Parameters
    ----------
    binned_data : np.ndarray
        Shape: classes × trials × neurons × bins

    num_discrete_bins : int
        Number of bins used to discretize calcium activity.

    expected_num_classes : int
        Default is 8.

    Returns
    -------
    noise_entropy_per_class : np.ndarray
        Shape: classes × bins

    noise_entropy_mean : np.ndarray
        Shape: bins
    """

    num_classes, num_trials, num_neurons, num_bins = binned_data.shape

    noise_entropy_per_class = np.zeros((num_classes, num_bins))

    for c in range(num_classes):
        for t in range(num_bins):

            neuron_entropies = []

            for n in range(num_neurons):

                # Calcium values across trials for one class, neuron, and time bin
                values = binned_data[c, :, n, t]

                discrete_values = discretize_quantile(
                    values,
                    num_discrete_bins=num_discrete_bins
                )

                H = empirical_entropy_discrete(discrete_values)

                neuron_entropies.append(H)

            noise_entropy_per_class[c, t] = np.nanmean(neuron_entropies)

    noise_entropy_mean = np.nanmean(noise_entropy_per_class, axis=0)

    return noise_entropy_per_class, noise_entropy_mean


def compute_signal_entropy_calcium(
    binned_data,
    num_discrete_bins=5,
    expected_num_classes=8
):
    """
    Compute signal entropy for calcium imaging data.

    Parameters
    ----------
    binned_data : np.ndarray
        Shape: classes × trials × neurons × bins

    num_discrete_bins : int
        Number of bins used to discretize class-mean calcium activity.

    expected_num_classes : int
        Default is 8.

    Returns
    -------
    signal_entropy : np.ndarray
        Shape: bins
    """

    num_classes, num_trials, num_neurons, num_bins = binned_data.shape

    # Average across trials
    # shape: classes × neurons × bins
    class_mean_data = np.nanmean(binned_data, axis=1)

    signal_entropy = np.zeros(num_bins)

    for t in range(num_bins):

        neuron_entropies = []

        for n in range(num_neurons):

            # Class-mean calcium activity across 8 classes
            values = class_mean_data[:, n, t]

            discrete_values = discretize_quantile(
                values,
                num_discrete_bins=num_discrete_bins
            )

            H = empirical_entropy_discrete(discrete_values)

            neuron_entropies.append(H)

        signal_entropy[t] = np.nanmean(neuron_entropies)

    return signal_entropy

def compute_signal_entropy_calcium_fixed_bins(
    binned_data,
    num_signal_bins=3
):
    """
    Compute signal entropy using fixed quantile edges per neuron.

    binned_data shape:
        classes × trials × neurons × bins
    """

    num_classes, num_trials, num_neurons, num_bins = binned_data.shape

    # Average trials within each class
    # shape: classes × neurons × bins
    class_mean_data = np.nanmean(binned_data, axis=1)

    signal_entropy_sum = np.zeros(num_bins)
    valid_neuron_count = np.zeros(num_bins)

    for n in range(num_neurons):

        # Fixed reference distribution for this neuron:
        # all classes × all time bins
        reference_values = class_mean_data[:, n, :].ravel()
        reference_values = reference_values[~np.isnan(reference_values)]

        if len(reference_values) == 0:
            continue

        if np.all(reference_values == reference_values[0]):
            continue

        edges = np.quantile(
            reference_values,
            np.linspace(0, 1, num_signal_bins + 1)
        )

        edges = np.unique(edges)

        if len(edges) <= 2:
            continue

        for t in range(num_bins):

            # Values across classes at this time bin
            values = class_mean_data[:, n, t]
            values = values[~np.isnan(values)]

            if len(values) == 0:
                continue

            discrete_values = np.digitize(values, edges[1:-1])

            H = empirical_entropy_discrete(discrete_values)

            signal_entropy_sum[t] += H
            valid_neuron_count[t] += 1

    signal_entropy = signal_entropy_sum / valid_neuron_count
    signal_entropy[valid_neuron_count == 0] = np.nan

    return signal_entropy

def compute_noise_entropy_calcium_fixed_bins(
    binned_data,
    num_noise_bins=5
):
    """
    Compute noise entropy using fixed quantile edges per class and neuron.

    binned_data shape:
        classes × trials × neurons × bins
    """

    num_classes, num_trials, num_neurons, num_bins = binned_data.shape

    noise_entropy_sum = np.zeros((num_classes, num_bins))
    valid_neuron_count = np.zeros((num_classes, num_bins))

    for c in range(num_classes):

        for n in range(num_neurons):

            # Fixed reference distribution for this class and neuron:
            # all trials × all time bins
            reference_values = binned_data[c, :, n, :].ravel()
            reference_values = reference_values[~np.isnan(reference_values)]

            if len(reference_values) == 0:
                continue

            if np.all(reference_values == reference_values[0]):
                continue

            edges = np.quantile(
                reference_values,
                np.linspace(0, 1, num_noise_bins + 1)
            )

            edges = np.unique(edges)

            if len(edges) <= 2:
                continue

            for t in range(num_bins):

                # Values across trials at this time bin
                values = binned_data[c, :, n, t]
                values = values[~np.isnan(values)]

                if len(values) == 0:
                    continue

                discrete_values = np.digitize(values, edges[1:-1])

                H = empirical_entropy_discrete(discrete_values)

                noise_entropy_sum[c, t] += H
                valid_neuron_count[c, t] += 1

    noise_entropy_per_class = noise_entropy_sum / valid_neuron_count
    noise_entropy_per_class[valid_neuron_count == 0] = np.nan

    noise_entropy_mean = np.nanmean(noise_entropy_per_class, axis=0)

    return noise_entropy_per_class, noise_entropy_mean


def compute_signal_noise_entropy_calcium(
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

    noise_entropy_per_class, noise_entropy_mean = compute_noise_entropy_calcium_fixed_width_bins(
        binned_data=binned_data)

    signal_entropy = compute_signal_entropy_calcium_fixed_width_bins(
        binned_data=binned_data)

    results = {
        "bin_size_ms": bin_size_ms,
        "original_resolution_ms": original_resolution_ms,
        "aggregation": aggregation,
        "bin_edges_ms": bin_edges_ms,
        "signal_entropy": signal_entropy,
        "noise_entropy_per_class": noise_entropy_per_class,
        "noise_entropy_mean": noise_entropy_mean,
        "binned_shape": binned_data.shape,
    }
    return results


def compute_signal_entropy_calcium_fixed_width_bins(
    binned_data,
    num_signal_bins=5,
    low_percentile=1,
    high_percentile=99
):
    """
    Compute signal entropy using fixed-width bins.

    Signal entropy:
        entropy across class-mean responses.

    binned_data shape:
        classes × trials × neurons × bins
    """

    num_classes, num_trials, num_neurons, num_bins = binned_data.shape

    # Average across trials
    # shape: classes × neurons × bins
    class_mean_data = np.nanmean(binned_data, axis=1)

    signal_entropy_sum = np.zeros(num_bins)
    valid_neuron_count = np.zeros(num_bins)

    for n in range(num_neurons):

        # Full history of this neuron across classes and time
        reference_values = class_mean_data[:, n, :].ravel()

        edges, low, high = make_fixed_width_edges(
            reference_values,
            num_bins=num_signal_bins,
            low_percentile=low_percentile,
            high_percentile=high_percentile
        )

        if edges is None:
            continue

        for t in range(num_bins):

            # 8 class means at this neuron and time bin
            values = class_mean_data[:, n, t]
            values = values[~np.isnan(values)]

            if len(values) == 0:
                continue

            # Clip extreme values to the fixed percentile range
            values = np.clip(values, low, high)

            discrete_values = np.digitize(values, edges[1:-1])

            H = empirical_entropy_discrete(discrete_values)

            signal_entropy_sum[t] += H
            valid_neuron_count[t] += 1

    signal_entropy = signal_entropy_sum / valid_neuron_count
    signal_entropy[valid_neuron_count == 0] = np.nan

    return signal_entropy


def compute_noise_entropy_calcium_fixed_width_bins(
    binned_data,
    num_noise_bins=5,
    low_percentile=1,
    high_percentile=99
):
    """
    Compute noise entropy using fixed-width bins.

    Noise entropy:
        trial-to-trial entropy within each class.

    binned_data shape:
        classes × trials × neurons × bins
    """

    num_classes, num_trials, num_neurons, num_bins = binned_data.shape

    noise_entropy_sum = np.zeros((num_classes, num_bins))
    valid_neuron_count = np.zeros((num_classes, num_bins))

    for c in range(num_classes):

        for n in range(num_neurons):

            # Full history of this class/neuron across trials and time
            reference_values = binned_data[c, :, n, :].ravel()

            edges, low, high = make_fixed_width_edges(
                reference_values,
                num_bins=num_noise_bins,
                low_percentile=low_percentile,
                high_percentile=high_percentile
            )

            if edges is None:
                continue

            for t in range(num_bins):

                # Trial values for one class, neuron, and time bin
                values = binned_data[c, :, n, t]
                values = values[~np.isnan(values)]

                if len(values) == 0:
                    continue

                # Clip extreme values to the fixed percentile range
                values = np.clip(values, low, high)

                discrete_values = np.digitize(values, edges[1:-1])

                H = empirical_entropy_discrete(discrete_values)

                noise_entropy_sum[c, t] += H
                valid_neuron_count[c, t] += 1

    noise_entropy_per_class = noise_entropy_sum / valid_neuron_count
    noise_entropy_per_class[valid_neuron_count == 0] = np.nan

    noise_entropy_mean = np.nanmean(noise_entropy_per_class, axis=0)

    return noise_entropy_per_class, noise_entropy_mean


############################################################################################ for cluster
print("Arguments passed to the script:", sys.argv)

# Get the job array index
session_id = int(sys.argv[1])
br = sys.argv[2]

#directory_name = sys.argv[3]
bin_size_ms = int(sys.argv[3])
#print('directory_name',directory_name)


###############################################################################################################################################

# Define the base path and create directories
Path = BIGDATA + '/Optimization_problem/Split_Merge/2_photon/'
Path = os.path.join(Path,'drifting_gratings')
os.makedirs(Path, exist_ok=True)


Path = os.path.join(Path, br)
os.makedirs(Path, exist_ok=True)

Path = os.path.join(Path,f'session_{session_id}')
os.makedirs(Path, exist_ok=True)


path_freq = os.path.join(Path, 'combined_frequency')
os.makedirs(path_freq, exist_ok=True)

Data = []
for i in range(2):
    directory_name = f'Initial_Data_class_{i}'
    path_Initial_Data = os.path.join(path_freq, directory_name)
    os.makedirs(path_Initial_Data, exist_ok=True)
    data_path = os.path.join(path_Initial_Data, "Data.npz")
    if os.path.exists(data_path):
        loaded = np.load(data_path)
        data_loaded = loaded['data']
        Data.extend(data_loaded)

data = np.array(Data)
##########################################################################################################################################

results = compute_signal_noise_entropy_calcium(
    data=data[:,:,:,50:50+60],
    bin_size_ms=bin_size_ms,
    original_resolution_ms=1
)

Signal_Entropy = results["signal_entropy"]
Noise_Entropy = results["noise_entropy_mean"]
bin_edges_ms = results["bin_edges_ms"]


############################################################################################

Path = BIGDATA + '/Optimization_problem/Analysis/2_photon/Entropy_combined_freq_fixed_width_bins/'
Path = os.path.join(Path,str(br))
os.makedirs(Path, exist_ok=True)

path_session = os.path.join(Path, f'session_{session_id}')
os.makedirs(path_session, exist_ok=True)

np.save(os.path.join(path_session, f"Signal_Entropy_{bin_size_ms}_ms.npy"), Signal_Entropy)
np.save(os.path.join(path_session, f"Noise_Entropy_{bin_size_ms}_ms.npy"), Noise_Entropy)

print('Done!')
