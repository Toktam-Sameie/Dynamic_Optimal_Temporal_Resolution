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
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../..')))
from integration_split.core import (
    split_train_test_zero_mean,
    bin_and_flatten,
    bin_mean_duplicate_and_flatten,
    train_and_evaluate,
    error_for_bins_old,
    error_for_bins,
    random_bin_edges,
    merged_history_to_edges,
    float_history_to_edges,
    generate_split_point,
    how_many_times_to_split,
    save_split_round_result,
    encode_decode_position,
    configure,
)
import os
BIGDATA = os.environ.get("BIGDATA", os.path.expanduser("~/bigdata"))  # data root
warnings.filterwarnings("ignore")
t1= time.time()
# =============================================================================
# DATA SPLITTING FOR YOUR 4D DATA
# =============================================================================
print('begining of the code')


# =============================================================================
# BINNING + CLASSIFIER
# =============================================================================


# =============================================================================
# BIN EDGE UTILITIES
# =============================================================================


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

def integration_split_pipeline(iteration_id, data, split_round_save_dir=None):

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

def run_integration_split_one_cluster_job(data, iteration_id, save_path):
    """
    Run exactly one split-merge iteration for one SLURM/cluster job.

    data shape: classes × trials × neurons × time
    """

    split_round_save_dir = os.path.splitext(save_path)[0] + "_split_rounds"

    final_edges, final_error, tracker = integration_split_pipeline(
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
Path = BIGDATA + '/Optimization_problem/Split_Merge/Gabors_fixed_neurons/'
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

# hand the run settings to the shared Integration-Split implementation
configure(
    clf=clf,
)


############################################################################################

print(f"Processing brain region: {br}")

# Set random seed using task ID and iteration ID
seed = 100 * iteration_ID +  iteration_ID^2 # Ensure unique seed for each job
np.random.seed(seed)
rng = random.Random(seed)
# Define the base path and create directories
Path = BIGDATA + '/Optimization_problem/Split_Merge/Gabors_fixed_neurons_results/'  # Define your base path
#Path = '../Optimization_problem/Split_Merge/Gabors/'

Path = os.path.join(Path, br)
os.makedirs(Path, exist_ok=True)

Path = os.path.join(Path,f'session_{session_id}')
os.makedirs(Path, exist_ok=True)


path_to_save = os.path.join(Path, f'No_StandartScaler_Mean_keep_dim_the_same_No_Penalty_warm_start_{C_REG}_Error_Tracker')
os.makedirs(path_to_save, exist_ok=True)


path_to_save = os.path.join(path_to_save, f'class_{start_point[0]}_{start_point[1]}')
os.makedirs(path_to_save, exist_ok=True)

save_path = os.path.join(
    path_to_save,
    f"split_merge_iteration_{iteration_ID}.pkl"
)


print('lets start.....')
results = run_integration_split_one_cluster_job(
    data=data,
    iteration_id=iteration_ID,
    save_path=save_path
)

print(f"Finished processing iteration {iteration_ID} for {br}")
print("Final edges:", results["final_edges"])
print("Final error:", results["final_error"])
t2= time.time()
print('total time for this job: ',t2-t1)
