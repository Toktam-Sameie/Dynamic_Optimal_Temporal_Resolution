import os
import sys
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from scipy.optimize import curve_fit

# ============================================================
# Helper: encode/decode positions
# ============================================================
def encode_decode_position(List_of_positions):
    """
    Creates dictionaries to encode 2D stimulus positions as class labels.

    Input:
        List_of_positions: list of tuples, e.g. [(0,0), (0,3), ...]

    Returns:
        encode_pos: dict mapping tuple -> integer label
        decode_pos: dict mapping integer label -> tuple
    """
    encode_pos = {pos: i for i, pos in enumerate(List_of_positions)}
    decode_pos = {i: pos for i, pos in enumerate(List_of_positions)}
    return encode_pos, decode_pos


# ============================================================
# Signal autocorrelation: population cosine similarity
# ============================================================
def sliding_population_cosine_scatter(
    data,
    classes=None,
    dt=1,
    eps=1e-12,
):
    """
    Computes signal autocorrelation using cosine similarity between
    class-averaged population vectors at different time bins.

    data shape:
        (n_classes, n_trials, n_neurons, T)

    Returns:
        results[c][0]["distance"]
        results[c][0]["similarity"]
    """

    n_classes, n_trials, n_neurons, T = data.shape

    if classes is None:
        classes = range(n_classes)

    results = {}

    # Average over trials: class mean response
    mean_data = np.nanmean(data, axis=1)  # (classes, neurons, time)

    for c in classes:
        results[c] = []

        X = mean_data[c, :, :]  # (neurons, time)
        X = X.T                 # (time, neurons)

        # Remove invalid or all-zero population vectors
        valid = np.isfinite(X).all(axis=1)
        valid &= np.linalg.norm(X, axis=1) > eps

        X_valid = X[valid]

        if X_valid.shape[0] < 2:
            continue

        C = cosine_similarity(X_valid)  # (valid_time, valid_time)

        valid_times = np.arange(T)[valid]
        D = np.abs(valid_times[:, None] - valid_times[None, :]) * dt

        # Upper triangle, excluding diagonal
        iu = np.triu_indices_from(C, k=1)

        distances = D[iu]
        similarities = C[iu]

        # Add lag 0 = 1
        distances = np.insert(distances, 0, 0)
        similarities = np.insert(similarities, 0, 1.0)

        results[c].append({
            "cosine_matrix": C,
            "distance": distances,
            "similarity": similarities,
        })

    return results


def average_signal_autocorrelation(signal_results):
    """
    Averages signal cosine similarity over classes for each temporal distance.

    Returns:
        distance
        signal_mean
        signal_sem
    """

    all_class_means = []
    common_d = None

    valid_classes = [c for c in signal_results if len(signal_results[c]) > 0]

    if len(valid_classes) == 0:
        return None, None, None

    for c in valid_classes:
        item = signal_results[c][0]

        d = item["distance"]
        s = item["similarity"]

        unique_d = np.unique(d)

        mean_s = np.array([
            np.nanmean(s[d == dist])
            for dist in unique_d
        ])

        if common_d is None:
            common_d = unique_d

        # Safety check: all classes should have the same distance grid
        if len(unique_d) != len(common_d) or not np.allclose(unique_d, common_d):
            raise ValueError("Signal distance grids are not consistent across classes.")

        all_class_means.append(mean_s)

    all_class_means = np.array(all_class_means)

    signal_mean = np.nanmean(all_class_means, axis=0)
    signal_sem = np.nanstd(all_class_means, axis=0) / np.sqrt(all_class_means.shape[0])

    return common_d, signal_mean, signal_sem


# ============================================================
# Noise autocorrelation: diagonal average of time-time corr matrix
# ============================================================
def temporal_corr_diagonal_average_whole_trial(
    data,
    classes=None,
    dt=1,
    lag_max=None,
    use_noise=True,
):
    """
    Computes temporal autocorrelation by building a time-by-time
    correlation matrix and averaging diagonals.

    data shape:
        (n_classes, n_trials, n_neurons, T)

    If use_noise=True:
        subtract class trial-average and use residuals.
        For each class, X has shape:
            time x (trials * neurons)

    If use_noise=False:
        use class-averaged activity.
        For each class, X has shape:
            time x neurons
    """

    n_classes, n_trials, n_neurons, T = data.shape

    if classes is None:
        classes = range(n_classes)

    if lag_max is None:
        lag_max = T - 1

    results = {}

    if use_noise:
        mean_data = np.nanmean(data, axis=1, keepdims=True)
        data_use = data - mean_data
    else:
        data_use = np.nanmean(data, axis=1)

    for c in classes:
        if use_noise:
            X = data_use[c]  # (trials, neurons, time)
            X = np.transpose(X, (2, 0, 1)).reshape(T, -1)
        else:
            X = data_use[c].T  # (time, neurons)

        valid = np.isfinite(X).all(axis=1)
        X = X[valid]

        if X.shape[0] < 2:
            results[c] = None
            continue

        R = np.corrcoef(X)

        max_lag = min(lag_max, R.shape[0] - 1)

        distance = np.arange(0, max_lag + 1) * dt

        mean_corr = [1.0]
        for k in range(1, max_lag + 1):
            mean_corr.append(np.nanmean(np.diag(R, k=k)))

        mean_corr = np.array(mean_corr)

        results[c] = {
            "corr_matrix": R,
            "distance": distance,
            "mean_corr": mean_corr,
        }

    return results


def average_noise_autocorrelation(noise_results):
    """
    Averages noise autocorrelation over classes.

    Returns:
        distance
        noise_mean
        noise_sem
    """

    all_noise = []
    common_d = None

    for c, res in noise_results.items():
        if res is None:
            continue

        if common_d is None:
            common_d = res["distance"]

        if len(res["distance"]) != len(common_d) or not np.allclose(res["distance"], common_d):
            raise ValueError("Noise distance grids are not consistent across classes.")

        all_noise.append(res["mean_corr"])

    if len(all_noise) == 0:
        return None, None, None

    all_noise = np.array(all_noise)

    noise_mean = np.nanmean(all_noise, axis=0)
    noise_sem = np.nanstd(all_noise, axis=0) / np.sqrt(all_noise.shape[0])

    return common_d, noise_mean, noise_sem


# ============================================================
# Effective exponential decay from integrated autocorrelation
# ============================================================
def effective_decay_from_integral(corr, max_lag=None, use_abs=False):
    """
    Converts integrated autocorrelation into an effective exponential
    decay parameter.

    Assumes an effective model:
        r(tau) = beta_eff ** tau

    For infinite exponential sum:
        S = beta / (1 - beta)

    Therefore:
        beta_eff = S / (1 + S)

    Notes:
        - lag 0 is excluded.
        - use_abs=False keeps the signed autocorrelation area.
        - use_abs=True uses absolute correlations.
    """

    corr = np.asarray(corr, dtype=float)

    if max_lag is None:
        max_lag = len(corr) - 1

    max_lag = min(max_lag, len(corr) - 1)

    r = corr[1:max_lag + 1]  # exclude lag 0
    r = r[np.isfinite(r)]

    if len(r) == 0:
        return np.nan, np.nan

    if use_abs:
        S = np.nansum(np.abs(r))
    else:
        S = np.nansum(r)

    # Avoid division problems when S is close to -1
    if np.isclose(1.0 + S, 0.0):
        beta_eff = np.nan
    else:
        beta_eff = S / (1.0 + S)

    return beta_eff, S


import numpy as np
from scipy.optimize import brentq
import os
BIGDATA = os.environ.get("BIGDATA", os.path.expanduser("~/bigdata"))  # data root


def effective_decay_from_integral(corr, max_lag=None, use_abs=False):
    """
    Estimate effective beta/rho from the finite integrated autocorrelation.

    Instead of assuming the infinite sum:

        S = beta / (1 - beta)

    this solves the finite-sample equation:

        S = sum_{tau=1}^{L} beta^tau

    where L = max_lag.

    Parameters
    ----------
    corr : array
        Autocorrelation curve including lag 0.

    max_lag : int or None
        Maximum lag included in the integral.
        If None, uses all available lags except lag 0.

    use_abs : bool
        If True, uses abs(corr) before summing.
        If False, uses signed correlations.

    Returns
    -------
    beta_eff : float
        Effective exponential decay parameter in [0, 1].

    S : float
        Integrated autocorrelation value.
    """

    corr = np.asarray(corr, dtype=float)

    if max_lag is None:
        max_lag = len(corr) - 1

    max_lag = min(max_lag, len(corr) - 1)

    r = corr[1:max_lag + 1]  # exclude lag 0
    r = r[np.isfinite(r)]

    if len(r) == 0:
        return np.nan, np.nan

    if use_abs:
        S = np.nansum(np.abs(r))
    else:
        S = np.nansum(r)

    L = len(r)

    # If the signed integral is negative, beta in [0, 1]
    # cannot reproduce it.
    if S <= 0:
        return 0.0, S

    # Maximum possible finite sum when beta = 1:
    # sum_{tau=1}^{L} 1^tau = L
    if S >= L:
        return 1.0, S

    def finite_sum_equation(beta):
        return np.sum(beta ** np.arange(1, L + 1)) - S

    beta_eff = brentq(finite_sum_equation, 0.0, 1.0)

    return beta_eff, S

def signal_model(tau, A, beta):
    return A * (beta ** tau)

def estimate_beta_curvefit(
    distance,
    signal_similarity,
    fit_min_lag=0,
    fit_max_lag=None,
):
    distance = np.asarray(distance)
    signal_similarity = np.asarray(signal_similarity)

    valid = np.isfinite(distance) & np.isfinite(signal_similarity)
    valid &= distance >= fit_min_lag

    if fit_max_lag is not None:
        valid &= distance <= fit_max_lag

    tau = distance[valid]
    y = signal_similarity[valid]

    A0 = y[0]
    beta0 = 0.9

    popt, pcov = curve_fit(
        signal_model,
        tau,
        y,
        bounds=([-np.inf, 0.0], [np.inf, 1.0]),
        maxfev=20000,
    )

    A, beta = popt
    y_fit = signal_model(tau, A, beta)

    return A , beta

# ============================================================
# Optional shuffle function placeholder
# ============================================================
def shuffle_spike_times_neuron_trial_independent(data, seed):
    """
    Optional control: independently shuffles time bins for each
    class/trial/neuron.

    This is included only in case you want to uncomment the shuffle line.
    """
    rng = np.random.default_rng(seed)
    shuffled = data.copy()

    n_classes, n_trials, n_neurons, T = shuffled.shape

    for c in range(n_classes):
        for tr in range(n_trials):
            for n in range(n_neurons):
                shuffled[c, tr, n, :] = shuffled[c, tr, n, rng.permutation(T)]

    return shuffled


# ============================================================
# Main cluster script
# ============================================================
if __name__ == "__main__":

    print("Arguments passed to the script:", sys.argv)

    if len(sys.argv) < 4:
        raise ValueError(
            "Usage: python estimate_integrated_autocorr_beta_rho.py "
            "<session_id> <br> <directory_name>"
        )

    # Get the job array inputs
    session_id = int(sys.argv[1])
    br = sys.argv[2]
    resolution = int(sys.argv[3])
    directory_name = sys.argv[4]

    print("session_id:", session_id)
    print("br:", br)
    print("directory_name:", directory_name)

    # ------------------------------------------------------------
    # Load data
    # ------------------------------------------------------------
    Path = BIGDATA + "/Optimization_problem/Split_Merge/Gabors_fixed_neurons/"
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

    Train_outputs = [tuple(i) for i in Train_outputs]
    Test_outputs = [tuple(i) for i in Test_outputs]

    parts = directory_name.split("_")
    start_point = (int(parts[2]), int(parts[3]))

    List_of_positions = []
    for i in range(3):
        for j in range(3):
            List_of_positions.append((start_point[0] + i * 3, start_point[1] + j * 3))

    encode_pos, decode_pos = encode_decode_position(List_of_positions)

    y_train = [encode_pos[i] for i in Train_outputs]
    y_test = [encode_pos[i] for i in Test_outputs]

    # Optional shuffle control:
    # data = shuffle_spike_times_neuron_trial_independent(data, seed=100)

    num_neurons = data.shape[2]
    data = data[:,:,:,249:249+250]

    num_bins = int(250/resolution)
    data = data.reshape(*data.shape[:-1], num_bins, resolution).sum(axis=-1)

    print("data shape:", data.shape)
    print("num_neurons:", num_neurons)

    # ------------------------------------------------------------
    # Parameters for autocorrelation estimation
    # ------------------------------------------------------------
    dt = 1
    lag_max = None
    max_lag_for_integral = 200
    use_abs_integral = False

    # ------------------------------------------------------------
    # Signal autocorrelation and beta
    # ------------------------------------------------------------
    signal_results = sliding_population_cosine_scatter(
        data=data,
        classes=None,
        dt=dt,
    )

    signal_distance, signal_mean, signal_sem = average_signal_autocorrelation(signal_results)

    if signal_mean is None:
        beta = np.nan
        signal_integral = np.nan
        print("Warning: signal autocorrelation could not be computed.")
    else:
        #beta, signal_integral = effective_decay_from_integral(
        #    signal_mean,
        #    max_lag=max_lag_for_integral,
        #    use_abs=use_abs_integral,
        #)

        C, beta = estimate_beta_curvefit(signal_distance,signal_mean,fit_min_lag=1,fit_max_lag=num_bins//3)

    # ------------------------------------------------------------
    # Noise autocorrelation and rho
    # ------------------------------------------------------------
    noise_results = temporal_corr_diagonal_average_whole_trial(
        data=data,
        classes=None,
        dt=dt,
        lag_max=lag_max,
        use_noise=True,
    )

    noise_distance, noise_mean, noise_sem = average_noise_autocorrelation(noise_results)

    if noise_mean is None:
        rho = np.nan
        noise_integral = np.nan
        print("Warning: noise autocorrelation could not be computed.")
    else:
        rho, noise_integral = effective_decay_from_integral(
            noise_mean,
            max_lag= num_bins//3,
            use_abs= use_abs_integral,
        )

    print("beta:", beta)
    print("rho:", rho)
    #print("signal_integral:", signal_integral)
    print("noise_integral:", noise_integral)

    # ------------------------------------------------------------
    # Save outputs
    # ------------------------------------------------------------
    Path = BIGDATA + f"/Optimization_problem/Analysis/Neuropixel_Allen/Curve_fit_Signal_Integrated_Autocorrelation_Time_finite_Noise/"
    Path = os.path.join(Path, br)
    os.makedirs(Path, exist_ok=True)

    Path = os.path.join(Path, f"session_{session_id}")
    os.makedirs(Path, exist_ok=True)

    parts = directory_name.split("_")
    start_point = (int(parts[2]),int(parts[3]))

    Path = os.path.join(Path, f'class_{start_point[0]}_{start_point[1]}')
    os.makedirs(Path, exist_ok=True)

    save_dir = os.path.join(Path, f'resolution_{resolution}')
    os.makedirs(save_dir, exist_ok=True)

    np.save(os.path.join(save_dir, "beta.npy"), beta)
    np.save(os.path.join(save_dir, "C.npy"), C)
    np.save(os.path.join(save_dir, "rho.npy"), rho)
    #np.save(os.path.join(save_dir, "signal_integral.npy"), signal_integral)
    #np.save(os.path.join(save_dir, "noise_integral.npy"), noise_integral)

    if signal_mean is not None:
        np.save(os.path.join(save_dir, "signal_distance.npy"), signal_distance)
        np.save(os.path.join(save_dir, "signal_mean.npy"), signal_mean)
        np.save(os.path.join(save_dir, "signal_sem.npy"), signal_sem)

    if noise_mean is not None:
        np.save(os.path.join(save_dir, "noise_distance.npy"), noise_distance)
        np.save(os.path.join(save_dir, "noise_mean.npy"), noise_mean)
        np.save(os.path.join(save_dir, "noise_sem.npy"), noise_sem)


    #np.save(os.path.join(save_dir, "summary.npy"), summary)

    print("Saved results to:", save_dir)
