"""Shared functions for integration_split.signal_noise_correlation_utils (deduplicated from the original scripts)."""
import numpy as np
import os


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


def autocorr_lags_1d(x, max_lag=5, demean=False):
    """
    Compute normalized autocorrelation R(tau) inside one short window.

    Parameters
    ----------
    x : array, shape (window_size,)
        One temporal signal inside the current window.
    max_lag : int
        Maximum lag tau.
    demean : bool
        If True, subtract the mean of the window before computing autocorrelation.

    Returns
    -------
    R : array, shape (max_lag + 1,)
        Autocorrelation values for tau = 0, 1, ..., max_lag.
    """

    x = np.asarray(x, dtype=float)

    if demean:
        x = x - np.mean(x)

    T = len(x)
    R = np.full(max_lag + 1, np.nan)

    for tau in range(max_lag + 1):

        x1 = x[:T - tau]
        x2 = x[tau:]

        denom = np.sqrt(np.sum(x1 ** 2) * np.sum(x2 ** 2))

        if denom > 0:
            R[tau] = np.sum(x1 * x2) / denom

    return R


def fit_discrete_decay(R, min_lag=1, max_lag=5):
    """
    Fit R(tau) = K * a^tau.

    log R(tau) = log K + tau * log a

    For signal:
        a = beta

    For noise:
        a = rho

    Parameters
    ----------
    R : array, shape (max_lag + 1,)
        Autocorrelation curve.
    min_lag : int
        First lag used for fitting.
    max_lag : int
        Last lag used for fitting.

    Returns
    -------
    K : float
        Amplitude/intercept term.
    a : float
        Discrete decay factor.
    """

    R = np.asarray(R, dtype=float)
    taus = np.arange(len(R))

    fit_taus = taus[min_lag:max_lag + 1]
    fit_R = R[min_lag:max_lag + 1]

    # log requires positive values
    valid = np.isfinite(fit_R) & (fit_R > 0)

    fit_taus = fit_taus[valid]
    fit_R = fit_R[valid]

    if len(fit_R) < 2:
        return np.nan, np.nan

    log_R = np.log(fit_R)

    slope, intercept = np.polyfit(fit_taus, log_R, 1)

    K = np.exp(intercept)
    a = np.exp(slope)

    return K, a


def compute_class_level_beta_rho_pipeline(
    path_to_save,
    data,
    window_size=20,
    step_size=1,
    max_lag=5,
    min_lag_fit=1,
    demean=False
):
    """
    Class-level sliding-window beta-rho pipeline.

    Data shape:
        data.shape = (classes, trials, neurons, times)

    Signal:
        signal[c, t] = average over trials and neurons:
            signal = data.mean(axis=(1, 2))

        For each class c and window:
            compute autocorrelation of one signal trace
            fit R_signal(tau) = K_signal * beta^tau

    Noise:
        class_mean[c, 1, n, t] = trial average for each class/neuron
        residual noise = data - class_mean

        Then:
            noise_power = noise ** 2
            noise_power_avg_neurons = noise_power.mean(axis=2)

        Shape:
            noise_power_avg_neurons.shape = (classes, trials, times)

        For each class c and window:
            compute autocorrelation for each trial's neuron-averaged noise power
            average R_noise over trials
            fit R_noise(tau) = K_noise * rho^tau

    Returns
    -------
    results : dict

        beta_signal: shape (classes, windows)
        rho_noise:   shape (classes, windows)

        K_signal:    shape (classes, windows)
        K_noise:     shape (classes, windows)

        signal_acfs: shape (classes, windows, max_lag + 1)
        noise_acfs:  shape (classes, windows, max_lag + 1)

        centers:     shape (windows,)
    """

    data = np.asarray(data, dtype=float)

    if data.ndim != 4:
        raise ValueError("data must have shape (classes, trials, neurons, times)")

    n_classes, n_trials, n_neurons, n_times = data.shape

    if window_size <= max_lag:
        raise ValueError("window_size should be larger than max_lag")

    if window_size > n_times:
        raise ValueError("window_size cannot be larger than number of time points")

    # --------------------------------------------------
    # Define signal and noise
    # --------------------------------------------------

    # Signal: average over trials and neurons
    signal = data.mean(axis=(1, 2))
    # shape: (classes, times)

    # Noise: residual around class-neuron trial mean
    class_mean = data.mean(axis=1, keepdims=True)
    # shape: (classes, 1, neurons, times)

    noise = data - class_mean
    # shape: (classes, trials, neurons, times)

    # Make noise positive by using residual power,
    # then average over neurons.
    noise_power = noise **2 #np.abs(noise)
    noise_power_avg_neurons = noise_power.mean(axis=2)
    # shape: (classes, trials, times)

    # --------------------------------------------------
    # Window centers
    # --------------------------------------------------

    starts = list(range(0, n_times - window_size + 1, step_size))
    centers = np.array([start + window_size / 2 for start in starts])
    n_windows = len(starts)

    # --------------------------------------------------
    # Storage
    # --------------------------------------------------

    beta_signal = np.full((n_classes, n_windows), np.nan)
    rho_noise = np.full((n_classes, n_windows), np.nan)

    K_signal = np.full((n_classes, n_windows), np.nan)
    K_noise = np.full((n_classes, n_windows), np.nan)

    signal_acfs = np.full((n_classes, n_windows, max_lag + 1), np.nan)
    noise_acfs = np.full((n_classes, n_windows, max_lag + 1), np.nan)

    # Optional diagnostic: number of valid traces used
    signal_valid = np.zeros((n_classes, n_windows), dtype=int)
    noise_valid = np.zeros((n_classes, n_windows), dtype=int)

    # --------------------------------------------------
    # Main loop
    # --------------------------------------------------

    for wi, start in enumerate(starts):

        end = start + window_size

        for c in range(n_classes):

            # ==================================================
            # SIGNAL: one trace per class
            # ==================================================

            x_signal = signal[c, start:end]
            # shape: (window_size,)

            R_signal = autocorr_lags_1d(
                x_signal,
                max_lag=max_lag,
                demean=demean
            )

            Ks, beta = fit_discrete_decay(
                R_signal,
                min_lag=min_lag_fit,
                max_lag=max_lag
            )

            signal_acfs[c, wi, :] = R_signal
            K_signal[c, wi] = Ks
            beta_signal[c, wi] = beta

            if np.any(np.isfinite(R_signal)):
                signal_valid[c, wi] = 1

            # ==================================================
            # NOISE: one trace per trial after averaging over neurons
            # ==================================================

            R_noise_trials = []

            for r in range(n_trials):

                x_noise = noise_power_avg_neurons[c, r, start:end]
                # shape: (window_size,)

                R = autocorr_lags_1d(
                    x_noise,
                    max_lag=max_lag,
                    demean=demean
                )

                R_noise_trials.append(R)

            R_noise_trials = np.array(R_noise_trials)
            R_noise_mean = np.nanmean(R_noise_trials, axis=0)

            Kn, rho = fit_discrete_decay(
                R_noise_mean,
                min_lag=min_lag_fit,
                max_lag=max_lag
            )

            noise_acfs[c, wi, :] = R_noise_mean
            K_noise[c, wi] = Kn
            rho_noise[c, wi] = rho

            noise_valid[c, wi] = np.sum(
                np.any(np.isfinite(R_noise_trials), axis=1)
            )


    np.save(os.path.join(path_to_save, f"beta_signal.npy"),beta_signal)
    np.save(os.path.join(path_to_save, f"rho_noise.npy"), rho_noise)

    return
