import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import os
import sys
from scipy.optimize import curve_fit
import warnings
warnings.filterwarnings("ignore")

def average_population_cosine_for_window(
    data,
    window_center,
    window_size,
    classes=None,
    dt=1,
    eps=1e-12,
):
    
    all_class_means = []
     
    n_classes, n_trials, n_neurons, T = data.shape

    if classes is None:
        classes = range(n_classes)

    half = window_size // 2
    start = int(window_center - half)
    end = start + window_size

    if start < 0 or end > T:
        raise ValueError(f"Window [{start}, {end}) is outside data range [0, {T}).")

    mean_data = np.nanmean(data, axis=1)  # (classes, neurons, time)

    all_distances = []
    all_similarities = []

    for c in classes:

        X = mean_data[c, :, start:end].T  # (window_size, neurons)

        valid = np.isfinite(X).all(axis=1)
        valid &= np.linalg.norm(X, axis=1) > eps

        X_valid = X[valid]

        if X_valid.shape[0] < 2:
            continue

        C = cosine_similarity(X_valid)

        valid_times = np.arange(start, end)[valid]
        D = np.abs(valid_times[:, None] - valid_times[None, :]) * dt

        iu = np.triu_indices_from(C, k=1)

        all_distances.append(D[iu])
        all_similarities.append(C[iu])
        #######################################################
        
        d = D[iu]
        s = C[iu]

        unique_d = np.unique(d)

        mean_s = np.array([
            np.nanmean(s[d == dist])
            for dist in unique_d
        ])

        all_class_means.append(mean_s)
#     print('mean_s',mean_s.shape)
    all_class_means = np.array(all_class_means)   # classes x distances
#     print('all_class_means',all_class_means.shape)
    mean_over_classes = np.nanmean(all_class_means, axis=0)

    return mean_over_classes



import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


def average_population_cosine_for_window(
    data,
    window_center,
    window_size,
    classes=None,
    dt=1,
    eps=1e-12,
):
    n_classes, n_trials, n_neurons, T = data.shape

    if classes is None:
        classes = range(n_classes)

    half = window_size // 2
    start = int(window_center - half)
    end = start + window_size

    if start < 0 or end > T:
        raise ValueError(
            f"Window [{start}, {end}) is outside data range [0, {T})."
        )

    # Shape: (classes, neurons, time)
    mean_data = np.nanmean(data, axis=1)

    all_class_means = []

    # Fixed lag indices: 1, 2, ..., window_size - 1
    lag_indices = np.arange(1, window_size)

    for c in classes:

        # Shape: (window_size, neurons)
        X = mean_data[c, :, start:end].T

        valid = np.isfinite(X).all(axis=1)
        valid &= np.linalg.norm(X, axis=1) > eps

        valid_indices = np.where(valid)[0]
        X_valid = X[valid]

        if X_valid.shape[0] < 2:
            print(
                f"Skipping class {c}: fewer than two valid time points."
            )
            continue

        # Pairwise cosine similarity
        C = cosine_similarity(X_valid)

        # Distances in time-bin indices
        lag_matrix = np.abs(
            valid_indices[:, None] - valid_indices[None, :]
        )

        iu = np.triu_indices_from(C, k=1)

        d = lag_matrix[iu]
        s = C[iu]

        # Always has shape: (window_size - 1,)
        mean_s = np.full(
            window_size - 1,
            np.nan,
            dtype=float
        )

        for lag in lag_indices:
            mask = d == lag

            if np.any(mask):
                mean_s[lag - 1] = np.nanmean(s[mask])

        # Only append arrays with the expected shape
        if mean_s.shape == (window_size - 1,):
            all_class_means.append(mean_s)
        else:
            print(
                f"Skipping class {c}: unexpected mean_s shape "
                f"{mean_s.shape}"
            )

    if len(all_class_means) == 0:
        raise ValueError(
            "No class produced a valid cosine-similarity result."
        )

    all_class_means = np.stack(
        all_class_means,
        axis=0
    )

    # Shape: (number_of_valid_classes, window_size - 1)
    #print("all_class_means shape:", all_class_means.shape)

    mean_over_classes = np.nanmean(
        all_class_means,
        axis=0
    )

    # Convert lag indices to actual time units if needed
    distances = lag_indices * dt

    #print("mean_over_classes shape:", mean_over_classes.shape)

    return mean_over_classes



def average_noise_corr_for_window(
    data,
    window_center,
    window_size,
    classes=None,
    dt=1,
    lag_min=0,
    lag_max=None,
):
    """
    data shape:
        (n_classes, n_trials, n_neurons, n_time)

    Computes noise temporal correlation for one window.

    Noise:
        subtract class trial-average response from each trial.

    Returns:
        mean_over_classes: average noise correlation over classes
        unique_lags: lag distances
    """

    n_classes, n_trials, n_neurons, T = data.shape

    if classes is None:
        classes = range(n_classes)

    if lag_max is None:
        lag_max = window_size - 1

    half = window_size // 2
    start = int(window_center - half)
    end = start + window_size

    if start < 0 or end > T:
        raise ValueError(f"Window [{start}, {end}) is outside data range [0, {T}).")

    # subtract class mean across trials
    mean_data = np.nanmean(data, axis=1, keepdims=True)
    noise_data = data - mean_data

    all_class_means = []
    unique_lags_ref = None

    for c in classes:
        # shape: (trials, neurons, window_size)
        X = noise_data[c, :, :, start:end]

        # reshape to: (time, trials * neurons)
        X = np.transpose(X, (2, 0, 1)).reshape(window_size, -1)

        valid = np.isfinite(X).all(axis=1)
        X = X[valid]

        if X.shape[0] < 2:
            continue

        R = np.corrcoef(X)

        max_lag = min(lag_max, R.shape[0] - 1)

        unique_lags = np.arange(lag_min, max_lag + 1) * dt

        mean_by_lag = np.array([
            np.nanmean(np.diag(R, k=k))
            for k in range(lag_min, max_lag + 1)
        ])

        if unique_lags_ref is None:
            unique_lags_ref = unique_lags

        all_class_means.append(mean_by_lag)

    all_class_means = np.asarray(all_class_means)

    mean_over_classes = np.nanmean(all_class_means, axis=0)

    return mean_over_classes, unique_lags_ref


# ============================================================
# Main cluster script
# ============================================================
if __name__ == "__main__":

    print("Arguments passed to the script:", sys.argv)

    # Get the job array inputs
    session_id = int(sys.argv[1])
    br = sys.argv[2]
    wc = int(sys.argv[4]) #Window Center
    directory_name = sys.argv[3]

    print("session_id:", session_id)
    print("br:", br)
    print("directory_name:", directory_name)
    # ------------------------------------------------------------
    # Load data
    # ------------------------------------------------------------
    Path = "../../bigdata/Optimization_problem/Split_Merge/natural_scenes_fixed_neurons/"
    Path = os.path.join(Path, br)
    os.makedirs(Path, exist_ok=True)

    Path = os.path.join(Path, f"session_{session_id}")
    os.makedirs(Path, exist_ok=True)

    path_Initial_Data = os.path.join(Path, directory_name)
    os.makedirs(path_Initial_Data, exist_ok=True)

    data_path = os.path.join(path_Initial_Data, "Data.npz")

    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Data file not found: {data_path}")

    loaded = np.load(data_path, allow_pickle=True)

    data = loaded["data"]
    Train_outputs = loaded["Train_outputs"]
    Test_outputs = loaded["Test_outputs"]
    print(f'data shape: {data.shape}')
    #Train_outputs = [tuple(i) for i in Train_outputs]
    #Test_outputs = [tuple(i) for i in Test_outputs]

    #parts = directory_name.split("_")
    #start_point = (int(parts[2]), int(parts[3]))

    #List_of_positions = []
    #for i in range(3):
    #    for j in range(3):
    #        List_of_positions.append((start_point[0] + i * 3, start_point[1] + j * 3))

    #encode_pos, decode_pos = encode_decode_position(List_of_positions)

    #y_train = [encode_pos[i] for i in Train_outputs]
    #y_test = [encode_pos[i] for i in Test_outputs]

    num_neurons = data.shape[2]
    #data = data[:,:,:,249:249+250]

    window_sizes = [4, 6, 8] + [10 * i for i in range(1, 31)]
    Signal_peak , Noise_peak = [] , []
    for ws in window_sizes:
        all_class_means = []
        common_d = None

        mean_over_classes  = average_population_cosine_for_window(
            data,
            window_center=wc,
            window_size=ws,
            dt=1
        )

        Signal_peak.append(mean_over_classes[0])



        ############################################# Noise
        noise_mean, noise_lags = average_noise_corr_for_window(
            data,
            window_center=wc,
            window_size=ws,
        )


        Noise_peak.append(noise_mean[1])

    # ------------------------------------------------------------
    # Save outputs
    # ------------------------------------------------------------
    Path = f"../../bigdata/Optimization_problem/Analysis/Neuropixel_Allen_natural_scenes/Signal_Noise_Correlation_Changing_Window_Size/"
    Path = os.path.join(Path, br)
    os.makedirs(Path, exist_ok=True)

    Path = os.path.join(Path, f"session_{session_id}")
    os.makedirs(Path, exist_ok=True)

    parts = directory_name.split("_")
    class_dir = f"group_{parts[3]}"

    save_dir = os.path.join(Path, class_dir)
    os.makedirs(save_dir, exist_ok=True)

    np.save(os.path.join(save_dir, f"Noise_peak_{wc}.npy"), Noise_peak)
    np.save(os.path.join(save_dir, f"Signal_peak_{wc}.npy"), Signal_peak)
    print('Done!')
