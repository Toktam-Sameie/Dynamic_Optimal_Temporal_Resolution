import os
import copy
import pickle
import numpy as np
from multiprocessing import Pool
import random
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from error_tracker import ErrorTracker
import sys
import time
import warnings
warnings.filterwarnings("ignore")
t1= time.time()
# =============================================================================
# DATA SPLITTING FOR YOUR 4D DATA
# =============================================================================
print('begining of the code')
def split_train_test_zero_mean(data, random_seed=0, test_size=15):
    """
    data shape: classes × trials × neurons × time

    1. Split trials class-wise.
    2. Build y_train and y_test.
    3. Compute one mean per neuron from training data only.
    4. Subtract this training mean from both train and test.

    Returns
    -------
    train_data : total_train_trials × neurons × time
    test_data  : total_test_trials  × neurons × time
    y_train    : total_train_trials
    y_test     : total_test_trials
    """

    data = np.asarray(data)
    n_classes, n_trials, n_neurons, n_time = data.shape

    train_data = []
    test_data = []

    for cls in range(n_classes):
        class_data = data[cls]  # trials × neurons × time

        class_train, class_test = train_test_split(
            class_data,
            test_size=test_size,
            random_state=random_seed,
            shuffle=True
        )

        train_data.extend(class_train)
        test_data.extend(class_test)

    train_data = np.asarray(train_data)
    test_data = np.asarray(test_data)

    # One mean per neuron, computed from training data only.
    # train_data shape: trials × neurons × time
    cell_mean = train_data.mean(axis=(0, 2), keepdims=True)

    train_data = train_data - cell_mean
    test_data = test_data - cell_mean

    return train_data, test_data


# =============================================================================
# BINNING + CLASSIFIER
# =============================================================================

def bin_and_flatten(data, bin_edges):
    """
    data shape: trials × neurons × time

    For each bin, average activity within that time interval.
    Then flatten neurons × bins into one feature vector per trial.

    Returns
    -------
    X : trials × features
    """

    data = np.asarray(data)

    bin_edges = sorted(set(int(e) for e in bin_edges))

    if len(bin_edges) < 2:
        raise ValueError("bin_edges must contain at least two values.")

    if bin_edges[0] != 0:
        raise ValueError("First bin edge must be 0.")

    if bin_edges[-1] > data.shape[-1]:
        raise ValueError("Last bin edge cannot exceed number of time points.")

    n_bins = len(bin_edges) - 1

    binned = np.stack(
        [
            data[:, :, bin_edges[i]:bin_edges[i + 1]].sum(axis=2)
            for i in range(n_bins)
        ],
        axis=2
    )  # trials × neurons × bins

    if np.isnan(binned).any():
        raise ValueError(f"NaN found in binned data. Edges were: {bin_edges}")

    X = binned.reshape(data.shape[0], -1)

    return X

def bin_mean_duplicate_and_flatten(data, bin_edges):
    """
    data shape: trials × neurons × time

    For each bin, average activity within that time interval.
    Then duplicate/fill that mean value across all time points in that bin.

    Example:
        if bin = [20, 30], mean is computed over 10 time points,
        then all time points 20:30 are replaced by that mean.

    Returns
    -------
    X : trials × features
        Flattened version of trials × neurons × time
    """

    data = np.asarray(data)

    bin_edges = sorted(set(int(e) for e in bin_edges))

    if len(bin_edges) < 2:
        raise ValueError("bin_edges must contain at least two values.")

    if bin_edges[0] != 0:
        raise ValueError("First bin edge must be 0.")

    if bin_edges[-1] > data.shape[-1]:
        raise ValueError("Last bin edge cannot exceed number of time points.")

    # Same shape as original data
    binned_reconstructed = np.zeros_like(data, dtype=float)

    for i in range(len(bin_edges) - 1):
        start = bin_edges[i]
        end = bin_edges[i + 1]

        if end <= start:
            raise ValueError(f"Invalid bin: [{start}, {end}]")

        # trials × neurons × 1
        bin_mean = data[:, :, start:end].mean(axis=2, keepdims=True)

        # Fill the whole interval with the same mean
        binned_reconstructed[:, :, start:end] = bin_mean

    if np.isnan(binned_reconstructed).any():
        raise ValueError(f"NaN found in reconstructed binned data. Edges were: {bin_edges}")

    # Flatten neurons × time
    X = binned_reconstructed.reshape(data.shape[0], -1)

    return X

def train_and_evaluate(X_train, X_test, y_train, y_test):
    """
    Logistic regression classifier.

    Returns
    -------
    error : float
        1 - test accuracy
    """

    #clf = LogisticRegression(
    #        penalty=None,
    #        max_iter=MAX_ITER,
    #        random_state=RANDOM_SEED,
    #        solver="lbfgs",
    #        multi_class="multinomial"
    #    )

    clf.fit(X_train, y_train)
    acc = clf.score(X_test, y_test)

    return 1.0 - acc


def error_for_bins_old(data_train, data_test, y_train, y_test, bin_edges):
    """
    Bin train/test data using bin_edges, train classifier, return test error.
    """

    X_train = bin_and_flatten(data_train, bin_edges)
    X_test = bin_and_flatten(data_test, bin_edges)

    return train_and_evaluate(X_train, X_test, y_train, y_test)

def error_for_bins(data_train, data_test, y_train, y_test, bin_edges):
    """
    Bin train/test data using bin_edges, train classifier, return test error.
    """

    X_train = bin_mean_duplicate_and_flatten(data_train, bin_edges)
    X_test = bin_mean_duplicate_and_flatten(data_test, bin_edges)

    return train_and_evaluate(X_train, X_test, y_train, y_test)


# =============================================================================
# BIN EDGE UTILITIES
# =============================================================================

def random_bin_edges(n_timepoints, mu, sigma, rng):
    """
    Generate random bin edges over [0, n_timepoints].
    Bin widths are sampled from Normal(mu, sigma), rounded to int.
    Minimum width is 1.
    """

    edges = [0]

    while True:
        width = max(1, int(round(rng.normal(mu, sigma))))
        next_edge = edges[-1] + width

        if next_edge >= n_timepoints:
            edges.append(n_timepoints)
            break

        edges.append(next_edge)

    return edges


def merged_history_to_edges(merged_bins_history, original_edges):
    """
    Convert merged-bin history back to bin edges.

    Example
    -------
    original_edges = [0, 5, 10, 20, 40]
    merged_bins_history = [[0, 1], [2], [3]]
    output = [0, 10, 20, 40]
    """

    edges = []

    for group in merged_bins_history:
        start_idx = group[0]
        edges.append(original_edges[start_idx])

    edges.append(original_edges[merged_bins_history[-1][-1] + 1])
    edges = sorted(set(edges))

    return edges


def float_history_to_edges(merged_bins_history_float):
    """
    Convert float/timepoint interval history to bin edges.

    Example
    -------
    [[0, 10], [10, 25], [25, 80]]
    output = [0, 10, 25, 80]
    """

    edges = [interval[0] for interval in merged_bins_history_float]
    edges.append(merged_bins_history_float[-1][-1])
    edges = sorted(set(edges))

    return edges


def generate_split_point(interval, rng):
    """
    Generate a split point inside interval [start, stop].
    Uses Beta(2,2), biased toward the middle.
    """

    values = np.arange(interval[0] + 1, interval[-1])

    if len(values) == 0:
        return None

    idx = int(round(rng.beta(2, 2) * (len(values) - 1)))

    return int(values[idx])


def how_many_times_to_split(length):
    """
    Number of random split attempts for a bin of given width.
    """

    if length <= 5:
        return 2
    elif length <= 10:
        return 2
    elif length <= 15:
        return 5
    elif length <= 25:
        return 7
    elif length <= 50:
        return 15
    elif length <= 75:
        return 20
    elif length <= 100:
        return 30
    else:
        return 50


# =============================================================================
# STEP 0 — INITIALIZATION
# =============================================================================

def step_0(data_train, data_test, y_train, y_test, n_timepoints, rng, tracker=None):
    """
    Generate random initial binning and compute baseline classification error.
    """

    bin_edges = random_bin_edges(n_timepoints, MU_BINS, SIGMA_BINS, rng)

    error_prev_step = error_for_bins(
        data_train,
        data_test,
        y_train,
        y_test,
        bin_edges
    )

    print(f"[step_0] initial bins: {bin_edges}")
    print(f"[step_0] initial error: {error_prev_step:.4f}")

    if tracker is not None:
        tracker.log("step_0", error_prev_step)

    return bin_edges, error_prev_step


# =============================================================================
# STEP 1 — RANDOM MERGING
# =============================================================================

def step_1(data_train, data_test, y_train, y_test,
           bin_edges, error_prev_step, rng, tracker=None):
    """
    Randomly try merging adjacent bins.
    Keep a merge only if it reduces classification error.
    """

    print("---------- step_1: random merging ----------")

    n_bins = len(bin_edges) - 1

    merged_bins_history = [[i] for i in range(n_bins)]
    merged_bins_history_for_loop = copy.deepcopy(merged_bins_history)
    merged_bins_history_for_while = list(copy.deepcopy(merged_bins_history))

    identical_times = 0

    for rnd in range(MERGE_ROUNDS):
        print(f"  round {rnd}")

        merged_bins_history_for_while = list(copy.deepcopy(merged_bins_history))

        while len(merged_bins_history_for_while) > 1:

            bin_interval = rng.choice(np.arange(len(merged_bins_history_for_while) - 1))
            merged_bins_history_for_while.pop(bin_interval)

            candidate = copy.deepcopy(merged_bins_history)

            candidate[bin_interval].extend(candidate[bin_interval + 1])

            candidate_edges = merged_history_to_edges(candidate, bin_edges)

            error_current = error_for_bins(
                data_train,
                data_test,
                y_train,
                y_test,
                candidate_edges
            )

            if error_current < error_prev_step:
                print(
                    f"    merging bins {bin_interval} and {bin_interval + 1}: "
                    f"{error_prev_step:.4f} -> {error_current:.4f}"
                )

                candidate.pop(bin_interval + 1)
                merged_bins_history = copy.deepcopy(candidate)
                merged_bins_history_for_while = list(copy.deepcopy(merged_bins_history))
                error_prev_step = error_current

                if tracker is not None:
                    tracker.log("step_1", error_current)

        are_identical = merged_bins_history_for_loop == merged_bins_history

        if are_identical:
            identical_times += 1
            if identical_times == 1:
                break
        else:
            merged_bins_history_for_loop = copy.deepcopy(merged_bins_history)

    print(f"  [step_1] final history: {merged_bins_history}")

    return merged_bins_history, error_prev_step


# =============================================================================
# STEP 2 RIGHT — PROGRESSIVE MERGING LEFT TO RIGHT
# =============================================================================

def step_2_right(data_train, data_test, y_train, y_test,
                 bin_edges, merged_bins_history, error_prev_step, rng, tracker=None):
    """
    Left-to-right progressive merging.
    Tries merging up to MERGE_UP_TO_WIN neighboring bins.
    """

    print("---------- step_2_right: progressive merging ----------")

    merged_bins_history_for_loop = copy.deepcopy(merged_bins_history)
    identical_times = 0

    for rnd in range(MERGE_ROUNDS):

        bin_interval = 0
        pointer = 1

        while pointer < len(merged_bins_history) - 1:

            for w in range(1, MERGE_UP_TO_WIN + 1):

                if bin_interval + w >= len(merged_bins_history):
                    break

                candidate = copy.deepcopy(merged_bins_history)

                merged_group = []
                for k in range(bin_interval, bin_interval + w + 1):
                    merged_group.extend(candidate[k])

                candidate[bin_interval] = merged_group

                indices_to_remove = set(range(bin_interval + 1, bin_interval + w + 1))
                candidate = [
                    v for i, v in enumerate(candidate)
                    if i not in indices_to_remove
                ]

                candidate_edges = merged_history_to_edges(candidate, bin_edges)

                error_current = error_for_bins(
                    data_train,
                    data_test,
                    y_train,
                    y_test,
                    candidate_edges
                )

                within_interval = candidate[bin_interval]

                if error_current < error_prev_step:
                    print(
                        f"    [step_2_right] merged bins {bin_interval}..{bin_interval + w}: "
                        f"{error_prev_step:.4f} -> {error_current:.4f}"
                    )

                    merged_bins_history = candidate
                    error_prev_step = error_current
                    pointer = within_interval[-1] + 1

                    if tracker is not None:
                        tracker.log("step2", error_current)

                    break

                else:
                    if w == MERGE_UP_TO_WIN or within_interval[-1] == len(bin_edges) - 2:
                        bin_interval += 1
                        pointer += 1
                        break

            else:
                bin_interval += 1
                pointer += 1

        are_identical = merged_bins_history_for_loop == merged_bins_history

        if are_identical:
            identical_times += 1
            if identical_times == 1:
                break
        else:
            merged_bins_history_for_loop = copy.deepcopy(merged_bins_history)

    print(f"  [step_2_right] final history: {merged_bins_history}")

    return merged_bins_history, error_prev_step


# =============================================================================
# STEP 2 LEFT — PROGRESSIVE MERGING RIGHT TO LEFT
# =============================================================================

def step_2_left(data_train, data_test, y_train, y_test,
                bin_edges, merged_bins_history, error_prev_step, rng, tracker=None):
    """
    Right-to-left progressive merging.
    Tries merging up to MERGE_UP_TO_WIN neighboring bins.
    """

    print("---------- step_2_left: progressive merging ----------")

    merged_bins_history_for_loop = copy.deepcopy(merged_bins_history)
    identical_times = 0

    for rnd in range(MERGE_ROUNDS):

        bin_interval = len(merged_bins_history) - 1
        pointer = len(merged_bins_history) - 1

        while pointer > 0:

            for w in range(1, MERGE_UP_TO_WIN + 1):

                if bin_interval - w < 0:
                    break

                candidate = copy.deepcopy(merged_bins_history)

                merged_group = []
                for k in range(bin_interval - w, bin_interval + 1):
                    merged_group.extend(candidate[k])

                target = bin_interval - w
                candidate[target] = merged_group

                indices_to_remove = set(range(target + 1, bin_interval + 1))
                candidate = [
                    v for i, v in enumerate(candidate)
                    if i not in indices_to_remove
                ]

                candidate_edges = merged_history_to_edges(candidate, bin_edges)

                error_current = error_for_bins(
                    data_train,
                    data_test,
                    y_train,
                    y_test,
                    candidate_edges
                )

                within_interval = candidate[target]

                if error_current < error_prev_step:
                    print(
                        f"    [step_2_left] merged bins {bin_interval - w}..{bin_interval}: "
                        f"{error_prev_step:.4f} -> {error_current:.4f}"
                    )

                    merged_bins_history = candidate
                    error_prev_step = error_current
                    pointer -= w
                    bin_interval = target

                    if tracker is not None:
                        tracker.log("step2", error_current)

                    break

                else:
                    if w == MERGE_UP_TO_WIN or within_interval[0] == 0:
                        bin_interval -= 1
                        pointer -= 1
                        break

            else:
                bin_interval -= 1
                pointer -= 1

        are_identical = merged_bins_history_for_loop == merged_bins_history

        if are_identical:
            identical_times += 1
            if identical_times == 1:
                break
        else:
            merged_bins_history_for_loop = copy.deepcopy(merged_bins_history)

    print(f"  [step_2_left] final history: {merged_bins_history}")

    return merged_bins_history, error_prev_step



def save_split_round_result(save_dir, iteration_id, split_round, edges, error, history_float, phase):
    """
    Save the current state of step_3 after each completed split round.

    A "round" here means one full pass through the current list of bins.
    Files are saved separately so you can inspect progress even if the job stops early.
    """
    if save_dir is None:
        return

    os.makedirs(save_dir, exist_ok=True)

    round_results = {
        "iteration_id": iteration_id,
        "split_round": split_round,
        "phase": phase,
        "current_edges": edges,
        "current_error": error,
        "merged_bins_history_float": history_float,
    }

    round_save_path = os.path.join(
        save_dir,
        f"split_merge_iteration_{iteration_id}_split_round_{split_round:03d}.pkl"
    )

    with open(round_save_path, "wb") as f:
        pickle.dump(round_results, f)

    print(
        f"  [step_3] saved {phase} round {split_round} "
        f"to {round_save_path}"
    )


# =============================================================================
# STEP 3 — SPLITTING
# =============================================================================

def step_3(data_train, data_test, y_train, y_test,
           bin_edges, merged_bins_history, error_prev_step, rng, n_timepoints,
           iteration_id=None, split_round_save_dir=None, tracker=None):
    """
    Iteratively try splitting bins.
    Keep a split only if it reduces classification error.
    If splitting stalls, run a short merging pass.
    """

    print("---------- step_3: splitting ----------")

    merged_bins_history_float = []

    for group in merged_bins_history:
        start = bin_edges[group[0]]
        stop = bin_edges[group[-1] + 1]
        merged_bins_history_float.append([start, stop])

    print(f"  initial float history: {merged_bins_history_float}")

    previous_float = copy.deepcopy(merged_bins_history_float)

    # Save the starting point of the splitting stage before any split round.
    if iteration_id is not None:
        save_split_round_result(
            split_round_save_dir,
            iteration_id,
            split_round=0,
            edges=float_history_to_edges(merged_bins_history_float),
            error=error_prev_step,
            history_float=copy.deepcopy(merged_bins_history_float),
            phase="initial_split_state"
        )

    list_for_bin_interval = list(range(len(merged_bins_history_float)))
    list_for_bin_interval_changing = list(range(len(merged_bins_history_float)))

    errors = [error_prev_step]
    rounds = 0
    No_split = 0

    bin_interval = rng.choice(list_for_bin_interval_changing)
    list_for_bin_interval_changing.remove(bin_interval)

    while rounds < SPLIT_ROUNDS:

        # ---------------------------------------------------------------------
        # SPLITTING PHASE
        # ---------------------------------------------------------------------
        if No_split < SPLIT_NO_SPLIT_PATIENCE:

            if len(list_for_bin_interval_changing) == 0:
                list_for_bin_interval_changing = copy.deepcopy(list_for_bin_interval)
                bin_interval = rng.choice(list_for_bin_interval_changing)
                list_for_bin_interval_changing.remove(bin_interval)
                rounds += 1
                continue

            t = merged_bins_history_float[bin_interval]
            width = int(t[-1] - t[0])

            if width <= 1:
                if list_for_bin_interval_changing:
                    bin_interval = rng.choice(list_for_bin_interval_changing)
                    list_for_bin_interval_changing.remove(bin_interval)
                continue

            split_times = how_many_times_to_split(width)

            for _ in range(split_times):

                sp = generate_split_point(t, rng)

                if sp is None:
                    continue

                new_iv1 = [t[0], sp]
                new_iv2 = [sp, t[-1]]

                candidate_float = copy.deepcopy(merged_bins_history_float)

                candidate_float.pop(bin_interval)
                candidate_float.insert(bin_interval, new_iv1)
                candidate_float.insert(bin_interval + 1, new_iv2)

                candidate_edges = float_history_to_edges(candidate_float)

                error_current = error_for_bins(
                    data_train,
                    data_test,
                    y_train,
                    y_test,
                    candidate_edges
                )

                if error_current < error_prev_step:
                    print(
                        f"    split bin {bin_interval} at t={sp}: "
                        f"{error_prev_step:.4f} -> {error_current:.4f}"
                    )

                    merged_bins_history_float = copy.deepcopy(candidate_float)
                    error_prev_step = error_current
                    list_for_bin_interval = list(range(len(merged_bins_history_float)))

                    if tracker is not None:
                        tracker.log("step_3", error_current)

                    break

            if len(list_for_bin_interval_changing) == 0:

                list_for_bin_interval_changing = copy.deepcopy(list_for_bin_interval)
                rounds += 1

                are_identical = previous_float == merged_bins_history_float

                if are_identical:
                    No_split += 1

                previous_float = copy.deepcopy(merged_bins_history_float)

                bin_interval = rng.choice(list_for_bin_interval_changing)
                list_for_bin_interval_changing.remove(bin_interval)

                errors.append(error_prev_step)

                if iteration_id is not None:
                    save_split_round_result(
                        split_round_save_dir,
                        iteration_id,
                        split_round=rounds,
                        edges=float_history_to_edges(merged_bins_history_float),
                        error=error_prev_step,
                        history_float=copy.deepcopy(merged_bins_history_float),
                        phase="split_round"
                    )

            else:
                bin_interval = rng.choice(list_for_bin_interval_changing)
                list_for_bin_interval_changing.remove(bin_interval)

        # ---------------------------------------------------------------------
        # MERGING PHASE WHEN SPLITTING STALLS
        # ---------------------------------------------------------------------
        if No_split == SPLIT_NO_SPLIT_PATIENCE:

            print("  stalled — running short merging pass")

            No_split = 0
            identical_times = 0

            bin_interval_m = 0
            window_m = 1

            while True:

                if bin_interval_m >= len(merged_bins_history_float) - 1:
                    break

                copy_float = copy.deepcopy(merged_bins_history_float)

                for j, t in enumerate(
                    merged_bins_history_float[bin_interval_m + 1:],
                    start=1
                ):

                    new_iv_l = merged_bins_history_float[bin_interval_m]
                    merged_iv = [new_iv_l[0], t[-1]]

                    candidate_float = copy.deepcopy(copy_float)

                    candidate_float.pop(bin_interval_m)
                    candidate_float.pop(bin_interval_m)
                    candidate_float.insert(bin_interval_m, merged_iv)

                    candidate_edges = float_history_to_edges(candidate_float)

                    error_current = error_for_bins(
                        data_train,
                        data_test,
                        y_train,
                        y_test,
                        candidate_edges
                    )

                    if error_current < error_prev_step:

                        print(
                            f"    short merge at bin {bin_interval_m}: "
                            f"{error_prev_step:.4f} -> {error_current:.4f}"
                        )

                        merged_bins_history_float = copy.deepcopy(candidate_float)
                        list_for_bin_interval = list(range(len(merged_bins_history_float)))
                        error_prev_step = error_current
                        window_m = 1

                        if tracker is not None:
                            tracker.log("step_3", error_current)

                        break

                    else:
                        if window_m == SPLIT_UP_TO_WIN or t[-1] == n_timepoints:
                            bin_interval_m += 1
                            window_m = 1
                            break

                        window_m += 1

            are_identical = previous_float == merged_bins_history_float

            if are_identical:
                identical_times += 1
                if identical_times == 1:
                    break

            previous_float = copy.deepcopy(merged_bins_history_float)

            if iteration_id is not None:
                save_split_round_result(
                    split_round_save_dir,
                    iteration_id,
                    split_round=rounds,
                    edges=float_history_to_edges(merged_bins_history_float),
                    error=error_prev_step,
                    history_float=copy.deepcopy(merged_bins_history_float),
                    phase="after_short_merge"
                )

    final_edges = float_history_to_edges(merged_bins_history_float)

    print(f"  [step_3] final edges: {final_edges}")
    print(f"  [step_3] final error: {error_prev_step:.4f}")

    return final_edges, error_prev_step


# =============================================================================
# FULL PIPELINE FOR ONE ITERATION
# =============================================================================

def split_merge_pipeline(iteration_id, data, split_round_save_dir=None):

    rng = np.random.RandomState(RANDOM_SEED + iteration_id)

    n_timepoints = data.shape[-1]

    tracker = ErrorTracker()

    data_train, data_test = split_train_test_zero_mean(
        data,
        random_seed=RANDOM_SEED + iteration_id,
        test_size=TEST_SIZE_PER_CLASS
    )

    bin_edges, error = step_0(
        data_train,
        data_test,
        y_train,
        y_test,
        n_timepoints,
        rng,
        tracker=tracker
    )

    if iteration_id % 2 == 0:

        merged_bins_history, error = step_1(
            data_train,
            data_test,
            y_train,
            y_test,
            bin_edges,
            error,
            rng,
            tracker=tracker
        )

        merged_bins_history, error = step_2_right(
            data_train,
            data_test,
            y_train,
            y_test,
            bin_edges,
            merged_bins_history,
            error,
            rng,
            tracker=tracker
        )

        merged_bins_history, error = step_2_left(
            data_train,
            data_test,
            y_train,
            y_test,
            bin_edges,
            merged_bins_history,
            error,
            rng,
            tracker=tracker
        )

    else:

        merged_bins_history, error = step_1(
            data_train,
            data_test,
            y_train,
            y_test,
            bin_edges,
            error,
            rng,
            tracker=tracker
        )

        merged_bins_history, error = step_2_left(
            data_train,
            data_test,
            y_train,
            y_test,
            bin_edges,
            merged_bins_history,
            error,
            rng,
            tracker=tracker
        )

        merged_bins_history, error = step_2_right(
            data_train,
            data_test,
            y_train,
            y_test,
            bin_edges,
            merged_bins_history,
            error,
            rng,
            tracker=tracker
        )

    final_edges, final_error = step_3(
        data_train,
        data_test,
        y_train,
        y_test,
        bin_edges,
        merged_bins_history,
        error,
        rng,
        n_timepoints,
        iteration_id=iteration_id,
        split_round_save_dir=split_round_save_dir,
        tracker=tracker
    )

    print(
        f"\n[iteration {iteration_id}] DONE — "
        f"final edges: {final_edges}  final error: {final_error:.4f}"
    )

    return final_edges, final_error, tracker


# =============================================================================
# RUN FUNCTION
# =============================================================================

def run_split_merge_one_cluster_job(data, iteration_id, save_path):
    """
    Run exactly one split-merge iteration for one SLURM/cluster job.

    data shape: classes × trials × neurons × time
    """

    split_round_save_dir = os.path.splitext(save_path)[0] + "_split_rounds"

    final_edges, final_error, tracker = split_merge_pipeline(
        iteration_id=iteration_id,
        data=data,
        split_round_save_dir=split_round_save_dir
    )

    results = {
        "iteration_id": iteration_id,
        "final_edges": final_edges,
        "final_error": final_error,
        "split_round_save_dir": split_round_save_dir
    }

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    with open(save_path, "wb") as f:
        pickle.dump(results, f)

    error_tracker_save_path = os.path.splitext(save_path)[0] + "_error_tracker.pkl"
    tracker.save(error_tracker_save_path)

    print(
        f"\n[iteration {iteration_id}] DONE — "
        f"edges: {final_edges}  error: {final_error:.4f}"
    )
    print(f"Results saved to {save_path}")
    print(f"Error tracker saved to {error_tracker_save_path}")

    return results

def encode_decode_position(List_of_positions):
    encode_pos = {}
    decode_pos = {}
    counter = 0 
    for pos in List_of_positions:
        encode_pos[pos] = counter
        decode_pos[counter] = pos
        counter +=1
    return encode_pos , decode_pos

############################################################################################ for cluster
print("Arguments passed to the script:", sys.argv)

# Get the job array index
session_id = int(sys.argv[1])
br = sys.argv[2]

directory_name = sys.argv[3]
C_REG = float(sys.argv[4])
iteration_ID = int(sys.argv[5])
print('directory_name',directory_name)


# =============================================================================
# CONFIGURATION
# =============================================================================

RANDOM_SEED = 100 * iteration_ID

# For your 2-photon data, you said you want 15 test trials per class
TEST_SIZE_PER_CLASS = 10

# Logistic regression settings
MAX_ITER = 1000
#C_REG = 0.01

# Split-merge parameters
MERGE_ROUNDS = 10
MERGE_UP_TO_WIN = 5

SPLIT_ROUNDS = 50
SPLIT_NO_SPLIT_PATIENCE = 5
SPLIT_UP_TO_WIN = 3

# Initial random bin-width distribution
MU_BINS = 25.0
SIGMA_BINS = 4.0

###############################################################################################################################################

# Define the base path and create directories
Path = '../../bigdata/Optimization_problem/Split_Merge/Gabors_fixed_neurons/'
#Path = '../Optimization_problem/Split_Merge/Gabors/'

Path = os.path.join(Path, br)
os.makedirs(Path, exist_ok=True)

Path = os.path.join(Path,f'session_{session_id}')
os.makedirs(Path, exist_ok=True)

path_Initial_Data = os.path.join(Path, directory_name)
os.makedirs(path_Initial_Data, exist_ok=True)


data_path = os.path.join(path_Initial_Data, "Data.npz")


loaded = np.load(data_path)

data = loaded['data']
Train_outputs = loaded['Train_outputs']
Test_outputs = loaded['Test_outputs'] 

Train_outputs = [tuple(i) for i in Train_outputs]
Test_outputs = [tuple(i) for i in Test_outputs]


parts = directory_name.split("_")
start_point = (int(parts[2]),int(parts[3]))

List_of_positions = []
for i in range(3):
    for j in range(3):
        List_of_positions.append((start_point[0]+i*3,start_point[1]+j*3))


encode_pos , decode_pos = encode_decode_position(List_of_positions)

y_train = [encode_pos[i] for i in Train_outputs]
y_test = [encode_pos[i] for i in Test_outputs]


# data = shuffle_spike_times_neuron_trial_independent(data,100*iteration_ID + 100)

num_neurons = data.shape[2]
############################################################################################
clf = LogisticRegression(
        penalty="l2",
        C=C_REG,
        warm_start=True,
        max_iter=MAX_ITER,
        random_state=RANDOM_SEED,
        solver="lbfgs",
        multi_class="multinomial")


############################################################################################

print(f"Processing brain region: {br}")

# Set random seed using task ID and iteration ID
seed = 100 * iteration_ID  # Ensure unique seed for each job
np.random.seed(seed)
rng = random.Random(seed)
# Define the base path and create directories
Path = '../../bigdata/Optimization_problem/Split_Merge/Gabors_fixed_neurons_results/'  # Define your base path
#Path = '../Optimization_problem/Split_Merge/Gabors/'

Path = os.path.join(Path, br)
os.makedirs(Path, exist_ok=True)

Path = os.path.join(Path,f'session_{session_id}')
os.makedirs(Path, exist_ok=True)


path_to_save = os.path.join(Path, f'No_StandartScaler_Mean_keep_dim_the_same_No_Penalty_warm_start_{C_REG}')
os.makedirs(path_to_save, exist_ok=True)



path_to_save = os.path.join(path_to_save, f'class_{start_point[0]}_{start_point[1]}')
os.makedirs(path_to_save, exist_ok=True)

save_path = os.path.join(
    path_to_save,
    f"split_merge_iteration_{iteration_ID}.pkl"
)


print('lets start.....')
results = run_split_merge_one_cluster_job(
    data=data,
    iteration_id=iteration_ID,
    save_path=save_path
)

print(f"Finished processing iteration {iteration_ID} for {br}")
print("Final edges:", results["final_edges"])
print("Final error:", results["final_error"])
t2= time.time()
print('total time for this job: ',t2-t1)