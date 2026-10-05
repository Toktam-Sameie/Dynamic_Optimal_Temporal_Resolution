import os
import sys
import copy
import pickle
import random
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import warnings
import os
BIGDATA = os.environ.get("BIGDATA", os.path.expanduser("~/bigdata"))  # data root
warnings.filterwarnings("ignore")
print('beginning of split-merge code')
print('Arguments passed to the script:', sys.argv)

# =============================================================================
# CONFIGURATION
# =============================================================================
DATA_ROOT = BIGDATA + '/Optimization_problem/IBL_Data_Fixed_Neurons/'
SAVE_ROOT = BIGDATA + '/Optimization_problem/Split_Merge/IBL_Fixed_Neurons/'

N_NEURONS_KEEP = 30
N_TRIALS_PER_CLASS_KEEP = 25
TEST_SIZE_PER_CLASS = 10

# Logistic regression settings
MAX_ITER = 1000
C_REG = 0.1

# Split-merge parameters
MERGE_ROUNDS = 10
MERGE_UP_TO_WIN = 5
SPLIT_ROUNDS = 50
SPLIT_NO_SPLIT_PATIENCE = 5
SPLIT_UP_TO_WIN = 3

# Initial random bin-width distribution
MU_BINS = 25.0
SIGMA_BINS = 4.0

# One cluster job per:
#     (session_id, brain_region, classification_problem, repetition)
#
# Usage:
#     python split_merge.py SESSION_ID BR DIRECTORY_NAME ITERATION_ID
#
# Example:
#     python split_merge.py 0 HVA classification_0 0
if len(sys.argv) < 5:
    raise ValueError(
        'Usage: python split_merge.py '
        'SESSION_ID BR DIRECTORY_NAME ITERATION_ID'
    )

session_id = int(sys.argv[1])
br = sys.argv[2]
directory_name = sys.argv[3]
iteration_id = int(sys.argv[4])

# =============================================================================
# DATA SPLITTING FOR 4D DATA
# =============================================================================
def split_train_test_zero_mean(data, random_seed=0, test_size=10):
    """
    data shape: classes x trials x neurons x time

    Returns
    -------
    train_data : total_train_trials x neurons x time
    test_data  : total_test_trials x neurons x time
    y_train    : total_train_trials
    y_test     : total_test_trials
    """
    data = np.asarray(data)
    n_classes, n_trials, n_neurons, n_time = data.shape

    train_data = []
    test_data = []
    y_train = []
    y_test = []

    for cls in range(n_classes):
        class_data = data[cls]

        class_train, class_test = train_test_split(
            class_data,
            test_size=test_size,
            random_state=random_seed,
            shuffle=True
        )

        train_data.extend(class_train)
        test_data.extend(class_test)
        y_train.extend([cls] * len(class_train))
        y_test.extend([cls] * len(class_test))

    train_data = np.asarray(train_data)
    test_data = np.asarray(test_data)
    y_train = np.asarray(y_train)
    y_test = np.asarray(y_test)

    # One mean per neuron, computed from training data only.
    cell_mean = train_data.mean(axis=(0, 2), keepdims=True)

    train_data = train_data - cell_mean
    test_data = test_data - cell_mean

    return train_data, test_data, y_train, y_test


# =============================================================================
# BINNING + CLASSIFIER
# =============================================================================
def bin_mean_duplicate_and_flatten(data, bin_edges):
    """
    data shape: trials x neurons x time
    For each bin, average activity within that interval and duplicate that mean
    across all time points in the bin. Then flatten neurons x time.
    """
    data = np.asarray(data)
    bin_edges = sorted(set(int(e) for e in bin_edges))

    if len(bin_edges) < 2:
        raise ValueError('bin_edges must contain at least two values.')
    if bin_edges[0] != 0:
        raise ValueError('First bin edge must be 0.')
    if bin_edges[-1] > data.shape[-1]:
        raise ValueError('Last bin edge cannot exceed number of time points.')

    binned_reconstructed = np.zeros_like(data, dtype=float)

    for i in range(len(bin_edges) - 1):
        start = bin_edges[i]
        end = bin_edges[i + 1]

        if end <= start:
            raise ValueError(f'Invalid bin: [{start}, {end}]')

        bin_mean = data[:, :, start:end].mean(axis=2, keepdims=True)
        binned_reconstructed[:, :, start:end] = bin_mean

    if np.isnan(binned_reconstructed).any():
        raise ValueError(f'NaN found in reconstructed binned data. Edges were: {bin_edges}')

    X = binned_reconstructed.reshape(data.shape[0], -1)
    return X


def train_and_evaluate(X_train, X_test, y_train, y_test, random_seed):

    clf.fit(X_train, y_train)
    acc = clf.score(X_test, y_test)
    return 1.0 - acc


def error_for_bins(data_train, data_test, y_train, y_test, bin_edges, random_seed):
    X_train = bin_mean_duplicate_and_flatten(data_train, bin_edges)
    X_test = bin_mean_duplicate_and_flatten(data_test, bin_edges)
    return train_and_evaluate(X_train, X_test, y_train, y_test, random_seed)


# =============================================================================
# BIN EDGE UTILITIES
# =============================================================================
def random_bin_edges(n_timepoints, mu, sigma, rng):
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
    edges = []
    for group in merged_bins_history:
        start_idx = group[0]
        edges.append(original_edges[start_idx])
    edges.append(original_edges[merged_bins_history[-1][-1] + 1])
    return sorted(set(edges))


def float_history_to_edges(merged_bins_history_float):
    edges = [interval[0] for interval in merged_bins_history_float]
    edges.append(merged_bins_history_float[-1][-1])
    return sorted(set(edges))


def generate_split_point(interval, rng):
    values = np.arange(interval[0] + 1, interval[-1])
    if len(values) == 0:
        return None
    idx = int(round(rng.beta(2, 2) * (len(values) - 1)))
    return int(values[idx])


def how_many_times_to_split(length):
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
def step_0(data_train, data_test, y_train, y_test, n_timepoints, rng, random_seed):
    bin_edges = random_bin_edges(n_timepoints, MU_BINS, SIGMA_BINS, rng)
    error_prev_step = error_for_bins(
        data_train, data_test, y_train, y_test, bin_edges, random_seed
    )
    print(f'[step_0] initial bins: {bin_edges}')
    print(f'[step_0] initial error: {error_prev_step:.4f}')
    return bin_edges, error_prev_step


# =============================================================================
# STEP 1 — RANDOM MERGING
# =============================================================================
def step_1(data_train, data_test, y_train, y_test, bin_edges, error_prev_step, rng, random_seed):
    print('---------- step_1: random merging ----------')
    n_bins = len(bin_edges) - 1
    merged_bins_history = [[i] for i in range(n_bins)]
    merged_bins_history_for_loop = copy.deepcopy(merged_bins_history)
    merged_bins_history_for_while = list(copy.deepcopy(merged_bins_history))
    identical_times = 0

    for rnd in range(MERGE_ROUNDS):
        print(f'  round {rnd}')
        merged_bins_history_for_while = list(copy.deepcopy(merged_bins_history))

        while len(merged_bins_history_for_while) > 1:
            bin_interval = rng.choice(np.arange(len(merged_bins_history_for_while) - 1))
            merged_bins_history_for_while.pop(bin_interval)
            candidate = copy.deepcopy(merged_bins_history)
            candidate[bin_interval].extend(candidate[bin_interval + 1])
            candidate_edges = merged_history_to_edges(candidate, bin_edges)
            error_current = error_for_bins(
                data_train, data_test, y_train, y_test, candidate_edges, random_seed
            )

            if error_current < error_prev_step:
                print(
                    f'    merging bins {bin_interval} and {bin_interval + 1}: '
                    f'{error_prev_step:.4f} -> {error_current:.4f}'
                )
                candidate.pop(bin_interval + 1)
                merged_bins_history = copy.deepcopy(candidate)
                merged_bins_history_for_while = list(copy.deepcopy(merged_bins_history))
                error_prev_step = error_current

        are_identical = merged_bins_history_for_loop == merged_bins_history
        if are_identical:
            identical_times += 1
            if identical_times == 1:
                break
        else:
            merged_bins_history_for_loop = copy.deepcopy(merged_bins_history)

    print(f'  [step_1] final history: {merged_bins_history}')
    return merged_bins_history, error_prev_step


# =============================================================================
# STEP 2 RIGHT — PROGRESSIVE MERGING LEFT TO RIGHT
# =============================================================================
def step_2_right(data_train, data_test, y_train, y_test, bin_edges, merged_bins_history, error_prev_step, rng, random_seed):
    print('---------- step_2_right: progressive merging ----------')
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
                candidate = [v for i, v in enumerate(candidate) if i not in indices_to_remove]
                candidate_edges = merged_history_to_edges(candidate, bin_edges)

                error_current = error_for_bins(
                    data_train, data_test, y_train, y_test, candidate_edges, random_seed
                )
                within_interval = candidate[bin_interval]

                if error_current < error_prev_step:
                    print(
                        f'    [step_2_right] merged bins {bin_interval}..{bin_interval + w}: '
                        f'{error_prev_step:.4f} -> {error_current:.4f}'
                    )
                    merged_bins_history = candidate
                    error_prev_step = error_current
                    pointer = within_interval[-1] + 1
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

    print(f'  [step_2_right] final history: {merged_bins_history}')
    return merged_bins_history, error_prev_step


# =============================================================================
# STEP 2 LEFT — PROGRESSIVE MERGING RIGHT TO LEFT
# =============================================================================
def step_2_left(data_train, data_test, y_train, y_test, bin_edges, merged_bins_history, error_prev_step, rng, random_seed):
    print('---------- step_2_left: progressive merging ----------')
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
                candidate = [v for i, v in enumerate(candidate) if i not in indices_to_remove]
                candidate_edges = merged_history_to_edges(candidate, bin_edges)

                error_current = error_for_bins(
                    data_train, data_test, y_train, y_test, candidate_edges, random_seed
                )
                within_interval = candidate[target]

                if error_current < error_prev_step:
                    print(
                        f'    [step_2_left] merged bins {bin_interval - w}..{bin_interval}: '
                        f'{error_prev_step:.4f} -> {error_current:.4f}'
                    )
                    merged_bins_history = candidate
                    error_prev_step = error_current
                    pointer -= w
                    bin_interval = target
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

    print(f'  [step_2_left] final history: {merged_bins_history}')
    return merged_bins_history, error_prev_step


# =============================================================================
# STEP 3 — SPLITTING
# =============================================================================
def step_3(data_train, data_test, y_train, y_test, bin_edges, merged_bins_history, error_prev_step, rng, n_timepoints, random_seed):
    print('---------- step_3: splitting ----------')

    merged_bins_history_float = []
    for group in merged_bins_history:
        start = bin_edges[group[0]]
        stop = bin_edges[group[-1] + 1]
        merged_bins_history_float.append([start, stop])

    print(f'  initial float history: {merged_bins_history_float}')

    previous_float = copy.deepcopy(merged_bins_history_float)
    list_for_bin_interval = list(range(len(merged_bins_history_float)))
    list_for_bin_interval_changing = list(range(len(merged_bins_history_float)))

    rounds = 0
    no_split = 0

    bin_interval = rng.choice(list_for_bin_interval_changing)
    list_for_bin_interval_changing.remove(bin_interval)

    while rounds < SPLIT_ROUNDS:
        if no_split < SPLIT_NO_SPLIT_PATIENCE:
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

                candidate_float = copy.deepcopy(merged_bins_history_float)
                candidate_float.pop(bin_interval)
                candidate_float.insert(bin_interval, [t[0], sp])
                candidate_float.insert(bin_interval + 1, [sp, t[-1]])
                candidate_edges = float_history_to_edges(candidate_float)

                error_current = error_for_bins(
                    data_train, data_test, y_train, y_test, candidate_edges, random_seed
                )

                if error_current < error_prev_step:
                    print(
                        f'    split bin {bin_interval} at t={sp}: '
                        f'{error_prev_step:.4f} -> {error_current:.4f}'
                    )
                    merged_bins_history_float = copy.deepcopy(candidate_float)
                    error_prev_step = error_current
                    list_for_bin_interval = list(range(len(merged_bins_history_float)))
                    break

            if len(list_for_bin_interval_changing) == 0:
                list_for_bin_interval_changing = copy.deepcopy(list_for_bin_interval)
                rounds += 1
                if previous_float == merged_bins_history_float:
                    no_split += 1
                previous_float = copy.deepcopy(merged_bins_history_float)
                bin_interval = rng.choice(list_for_bin_interval_changing)
                list_for_bin_interval_changing.remove(bin_interval)
            else:
                bin_interval = rng.choice(list_for_bin_interval_changing)
                list_for_bin_interval_changing.remove(bin_interval)

        if no_split == SPLIT_NO_SPLIT_PATIENCE:
            print('  stalled — running short merging pass')
            no_split = 0
            identical_times = 0
            bin_interval_m = 0
            window_m = 1

            while True:
                if bin_interval_m >= len(merged_bins_history_float) - 1:
                    break

                copy_float = copy.deepcopy(merged_bins_history_float)

                for j, t in enumerate(merged_bins_history_float[bin_interval_m + 1:], start=1):
                    new_iv_l = merged_bins_history_float[bin_interval_m]
                    merged_iv = [new_iv_l[0], t[-1]]
                    candidate_float = copy.deepcopy(copy_float)
                    candidate_float.pop(bin_interval_m)
                    candidate_float.pop(bin_interval_m)
                    candidate_float.insert(bin_interval_m, merged_iv)
                    candidate_edges = float_history_to_edges(candidate_float)

                    error_current = error_for_bins(
                        data_train, data_test, y_train, y_test, candidate_edges, random_seed
                    )

                    if error_current < error_prev_step:
                        print(
                            f'    short merge at bin {bin_interval_m}: '
                            f'{error_prev_step:.4f} -> {error_current:.4f}'
                        )
                        merged_bins_history_float = copy.deepcopy(candidate_float)
                        list_for_bin_interval = list(range(len(merged_bins_history_float)))
                        error_prev_step = error_current
                        window_m = 1
                        break
                    else:
                        if window_m == SPLIT_UP_TO_WIN or t[-1] == n_timepoints:
                            bin_interval_m += 1
                            window_m = 1
                            break
                        window_m += 1

            if previous_float == merged_bins_history_float:
                identical_times += 1
                if identical_times == 1:
                    break

            previous_float = copy.deepcopy(merged_bins_history_float)

    final_edges = float_history_to_edges(merged_bins_history_float)
    print(f'  [step_3] final edges: {final_edges}')
    print(f'  [step_3] final error: {error_prev_step:.4f}')
    return final_edges, error_prev_step


# =============================================================================
# FULL PIPELINE + RUN FUNCTION
# =============================================================================
def integration_split_pipeline(iteration_id, data):
    random_seed = 100 * iteration_id
    rng = np.random.RandomState(random_seed + iteration_id)
    n_timepoints = data.shape[-1]

    data_train, data_test, y_train, y_test = split_train_test_zero_mean(
        data,
        random_seed=random_seed + iteration_id,
        test_size=TEST_SIZE_PER_CLASS
    )

    bin_edges, error = step_0(
        data_train, data_test, y_train, y_test, n_timepoints, rng, random_seed
    )

    if iteration_id % 2 == 0:
        merged_bins_history, error = step_1(
            data_train, data_test, y_train, y_test, bin_edges, error, rng, random_seed
        )
        merged_bins_history, error = step_2_right(
            data_train, data_test, y_train, y_test, bin_edges, merged_bins_history, error, rng, random_seed
        )
        merged_bins_history, error = step_2_left(
            data_train, data_test, y_train, y_test, bin_edges, merged_bins_history, error, rng, random_seed
        )
    else:
        merged_bins_history, error = step_1(
            data_train, data_test, y_train, y_test, bin_edges, error, rng, random_seed
        )
        merged_bins_history, error = step_2_left(
            data_train, data_test, y_train, y_test, bin_edges, merged_bins_history, error, rng, random_seed
        )
        merged_bins_history, error = step_2_right(
            data_train, data_test, y_train, y_test, bin_edges, merged_bins_history, error, rng, random_seed
        )

    final_edges, final_error = step_3(
        data_train, data_test, y_train, y_test,
        bin_edges, merged_bins_history, error, rng, n_timepoints, random_seed
    )

    print(
        f'\n[iteration {iteration_id}] DONE — '
        f'final edges: {final_edges}  final error: {final_error:.4f}'
    )
    return final_edges, final_error





def load_fixed_data(session_id, br, directory_name):
    """
    Load one fixed IBL dataset for one job.

    Expected input folder:
        DATA_ROOT / br / session_{session_id} / directory_name /
            Fixed_Data_30_random_neurons_50_trials / Data.npy

    There is no generated-session loop here. Different session_{i} folders
    should be handled by different cluster jobs / sh-file arguments.
    """
    data_path = os.path.join(
        DATA_ROOT,
        br,
        f'session_{session_id}',
        directory_name,
        'Data.npy'
    )

    if not os.path.exists(data_path):
        raise FileNotFoundError(f'Fixed data not found: {data_path}')

    data = np.load(data_path)
    print(f'Loaded fixed data: {data_path}', flush=True)
    print(f'Fixed data shape: {data.shape}', flush=True)

    expected_prefix = (2, N_TRIALS_PER_CLASS_KEEP, N_NEURONS_KEEP)
    if data.shape[:3] != expected_prefix:
        raise RuntimeError(
            f'Expected data shape to start with {expected_prefix}, got {data.shape}'
        )

    return data, data_path


def run_integration_split_one_job(data, data_path):
    """
    Run split-merge for one fixed dataset and one repetition/iteration.
    """
    save_dir = os.path.join(
        SAVE_ROOT,
        br,
        f'session_{session_id}',
        directory_name,
        f'iteration_{iteration_id}'
    )
    os.makedirs(save_dir, exist_ok=True)

    save_path = os.path.join(save_dir, 'split_merge_results.pkl')

    final_edges, final_error = integration_split_pipeline(iteration_id=iteration_id, data=data)

    # Keep results minimal: important identifiers, final edges, final error.
    results = {
        'session_id': int(session_id),
        'brain_region': br,
        'classification_problem': directory_name,
        'iteration_id': int(iteration_id),
        'input_data_path': data_path,
        'data_shape': tuple(int(x) for x in data.shape),
        'final_edges': final_edges,
        'final_error': float(final_error),
    }

    with open(save_path, 'wb') as f:
        pickle.dump(results, f)

    txt_path = os.path.join(save_dir, 'split_merge_summary.txt')
    with open(txt_path, 'w') as f:
        f.write(f"session_id: {session_id}\n")
        f.write(f"brain_region: {br}\n")
        f.write(f"classification_problem: {directory_name}\n")
        f.write(f"iteration_id: {iteration_id}\n")
        f.write(f"input_data_path: {data_path}\n")
        f.write(f"data_shape: {data.shape}\n")
        f.write(f"final_error: {final_error}\n")
        f.write(f"final_edges: {final_edges}\n")

    print(f'Results saved to {save_path}', flush=True)
    print(f'Summary saved to {txt_path}', flush=True)
    return results

# =============================================================================
RANDOM_SEED = 100 * iteration_id
clf = LogisticRegression(
        penalty=None,
        warm_start=True,
        max_iter=MAX_ITER,
        random_state=RANDOM_SEED,
        solver="lbfgs",
        multi_class="multinomial")
# =============================================================================
# MAIN
# =============================================================================
def main():
    print('=' * 90, flush=True)
    print(
        f'Running split-merge: session={session_id}, br={br}, '
        f'classification={directory_name}, repetition={iteration_id}',
        flush=True
    )
    print('=' * 90, flush=True)

    seed = 100 * iteration_id
    np.random.seed(seed)
    random.seed(seed)

    data, data_path = load_fixed_data(
        session_id=session_id,
        br=br,
        directory_name=directory_name,
    )

    results = run_integration_split_one_job(data=data, data_path=data_path)

    print('Final edges:', results['final_edges'], flush=True)
    print('Final error:', results['final_error'], flush=True)
    print('successful: completed split-merge for one job', flush=True)


if __name__ == '__main__':
    main()
