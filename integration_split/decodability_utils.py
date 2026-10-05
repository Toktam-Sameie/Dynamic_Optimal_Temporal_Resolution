"""Shared functions for integration_split.decodability_utils (deduplicated from the original scripts)."""
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
import numpy as np
from sklearn.model_selection import train_test_split


def compute_sliding_window_f1(
    data,
    window_size=10,
    step_size=1,
    test_size=0.2,
    split_seed=0,
    penalty="l2",
    C=1.0,
    max_iter=1000,
):
    
    num_classes, num_trials, num_neurons, num_timepoints = data.shape

    starts = np.arange(0, num_timepoints - window_size + 1, step_size)
    ends = starts + window_size
    window_centers = starts + window_size // 2

    num_windows = len(starts)
    f1_over_time = np.zeros(num_windows)

    # Labels: class identity for each trial
    y = np.repeat(np.arange(num_classes), num_trials)

    # One fixed split seed for this repeat/job


    for wi, (start, end) in enumerate(zip(starts, ends)):

        # Keep full spike train inside the sliding window
        # Shape: classes, trials, neurons, window_size
        X_window = data[:, :, :, start:end]

        # Flatten neurons and time into features
        # Shape: samples, neurons * window_size
        X = X_window.reshape(
            num_classes * num_trials,
            num_neurons * window_size
        )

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
            )
        )

        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)

        f1_over_time[wi] = f1_score(
            y_test,
            y_pred,
            average="macro"
        )

    return window_centers, f1_over_time
