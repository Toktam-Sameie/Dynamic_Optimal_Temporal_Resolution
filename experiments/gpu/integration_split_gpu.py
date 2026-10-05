import os
import copy
import pickle
import numpy as np
import random
import sys
import warnings

import torch
import torch.nn.functional as F
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../..')))
from integration_split.core import (
    random_bin_edges,
    merged_history_to_edges,
    float_history_to_edges,
    generate_split_point,
    how_many_times_to_split,
    save_split_round_result,
    encode_decode_position,
)
import os
BIGDATA = os.environ.get("BIGDATA", os.path.expanduser("~/bigdata"))  # data root

#warnings.filterwarnings("ignore")
#TORCH_DTYPE = torch.float64
# Make matmul faster on Ampere/Ada GPUs. This does not move data to CPU.
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

# =============================================================================
# DATA SPLITTING FOR YOUR 4D DATA — GPU VERSION
# =============================================================================
print('begining of the GPU code')

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TORCH_DTYPE = torch.float32

def split_train_test_zero_mean_gpu(data, random_seed=0, test_size=15, device=DEVICE):
    """
    data shape: classes × trials × neurons × time

    GPU version:
    1. Move the full 4D data to GPU once.
    2. Split trials class-wise using CPU-generated indices only.
    3. Keep train/test tensors on GPU.
    4. Compute the training-cell mean on GPU and subtract it on GPU.

    Returns
    -------
    train_data : GPU tensor, total_train_trials × neurons × time
    test_data  : GPU tensor, total_test_trials  × neurons × time
    """

    data_gpu = torch.as_tensor(data, dtype=TORCH_DTYPE, device=device)
    n_classes, n_trials, n_neurons, n_time = data_gpu.shape

    if test_size >= n_trials:
        raise ValueError("test_size must be smaller than the number of trials per class.")

    rng_np = np.random.RandomState(random_seed)

    train_data = []
    test_data = []

    for cls in range(n_classes):
        perm = rng_np.permutation(n_trials)
        test_idx = torch.as_tensor(perm[:test_size], dtype=torch.long, device=device)
        train_idx = torch.as_tensor(perm[test_size:], dtype=torch.long, device=device)

        class_data = data_gpu[cls]  # trials × neurons × time
        train_data.append(class_data.index_select(0, train_idx))
        test_data.append(class_data.index_select(0, test_idx))

    train_data = torch.cat(train_data, dim=0)
    test_data = torch.cat(test_data, dim=0)

    # One mean per neuron, computed from training data only.
    cell_mean = train_data.mean(dim=(0, 2), keepdim=True)

    train_data = train_data - cell_mean
    test_data = test_data - cell_mean

    return train_data.contiguous(), test_data.contiguous()


# =============================================================================
# BINNING + CLASSIFIER — GPU VERSION
# =============================================================================

def precompute_time_cumsum(data_gpu):
    """
    Precompute cumulative sums over time once on GPU.

    Input data shape: trials × neurons × time
    Output shape: trials × neurons × (time + 1)

    Then the sum over [start:end] is:
        cumsum[:, :, end] - cumsum[:, :, start]
    """
    zero = torch.zeros(
        data_gpu.shape[0],
        data_gpu.shape[1],
        1,
        dtype=data_gpu.dtype,
        device=data_gpu.device,
    )
    return torch.cat([zero, torch.cumsum(data_gpu, dim=2)], dim=2).contiguous()


def bin_mean_duplicate_and_flatten_gpu(cumsum_data, bin_edges):
    """
    GPU equivalent of your current bin_mean_duplicate_and_flatten.

    Important:
    - Input is already a GPU cumulative-sum tensor.
    - Output stays on GPU.
    - No NumPy conversion.
    - Feature dimension remains neurons × original_time.

    cumsum_data shape: trials × neurons × (time + 1)
    """

    bin_edges = sorted(set(int(e) for e in bin_edges))
    n_time = cumsum_data.shape[-1] - 1

    if len(bin_edges) < 2:
        raise ValueError("bin_edges must contain at least two values.")
    if bin_edges[0] != 0:
        raise ValueError("First bin edge must be 0.")
    if bin_edges[-1] > n_time:
        raise ValueError("Last bin edge cannot exceed number of time points.")

    n_trials, n_neurons, _ = cumsum_data.shape
    reconstructed = torch.empty(
        n_trials,
        n_neurons,
        n_time,
        dtype=cumsum_data.dtype,
        device=cumsum_data.device,
    )

    for i in range(len(bin_edges) - 1):
        start = bin_edges[i]
        end = bin_edges[i + 1]

        if end <= start:
            raise ValueError(f"Invalid bin: [{start}, {end}]")

        interval_sum = cumsum_data[:, :, end] - cumsum_data[:, :, start]
        interval_mean = interval_sum / float(end - start)

        # Fill the whole original interval with the same mean.
        reconstructed[:, :, start:end] = interval_mean.unsqueeze(-1)

    return reconstructed.reshape(n_trials, n_neurons * n_time).contiguous()


def train_and_evaluate_gpu(X_train, X_test, y_train, y_test):
    """
    Full-batch multinomial logistic regression on GPU.

    This replaces:
        StandardScaler() + sklearn LogisticRegression(...)

    Everything stays on GPU except the final scalar error, which must become
    a Python float so the split-merge search can compare candidates.

    Notes:
    - Your uploaded script uses penalty=None, so default WEIGHT_DECAY = 0.0.
    - Use GPU_SOLVER='adamw' for speed.
    - Use GPU_SOLVER='lbfgs' if you want something closer to sklearn lbfgs,
      but it may be slower.
    """

    # StandardScaler equivalent, fit only on training set.
    mean = X_train.mean(dim=0, keepdim=True)
    std = X_train.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-6)

    X_train = (X_train - mean) / std
    X_test = (X_test - mean) / std

    n_features = X_train.shape[1]
    n_classes = int(torch.max(y_train).item()) + 1

    # Zero initialization is deterministic and valid for convex logistic regression.
    W = torch.zeros(n_classes, n_features, dtype=X_train.dtype, device=X_train.device, requires_grad=True)
    b = torch.zeros(n_classes, dtype=X_train.dtype, device=X_train.device, requires_grad=True)

    if GPU_SOLVER.lower() == "lbfgs":
        optimizer = torch.optim.LBFGS(
            [W, b],
            lr=LBFGS_LR,
            max_iter=MAX_ITER,
            history_size=LBFGS_HISTORY_SIZE,
            line_search_fn="strong_wolfe",
        )

        def closure():
            optimizer.zero_grad(set_to_none=True)
            logits = F.linear(X_train, W, b)
            loss = F.cross_entropy(logits, y_train)
            if WEIGHT_DECAY > 0:
                loss = loss + 0.5 * WEIGHT_DECAY * (W * W).sum()
            loss.backward()
            return loss

        optimizer.step(closure)

    else:
        optimizer = torch.optim.AdamW(
            [W, b],
            lr=TORCH_LR,
            weight_decay=WEIGHT_DECAY,
        )

        previous_loss = None

        for epoch in range(TORCH_EPOCHS):
            optimizer.zero_grad(set_to_none=True)
            logits = F.linear(X_train, W, b)
            loss = F.cross_entropy(logits, y_train)

            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite loss encountered during GPU logistic regression.")

            loss.backward()
            optimizer.step()

            if EARLY_STOP_TOL is not None and epoch % 10 == 0:
                current_loss = float(loss.detach().cpu())
                if previous_loss is not None and abs(previous_loss - current_loss) < EARLY_STOP_TOL:
                    break
                previous_loss = current_loss

    with torch.no_grad():
        pred = F.linear(X_test, W, b).argmax(dim=1)
        acc = (pred == y_test).float().mean()

    return 1.0 - float(acc.detach().cpu())


def error_for_bins(data_train, data_test, y_train, y_test, bin_edges):
    """
    data_train/data_test are GPU cumulative-sum tensors.
    y_train/y_test are GPU label tensors.
    """

    X_train = bin_mean_duplicate_and_flatten_gpu(data_train, bin_edges)
    X_test = bin_mean_duplicate_and_flatten_gpu(data_test, bin_edges)

    return train_and_evaluate_gpu(X_train, X_test, y_train, y_test)


# =============================================================================
# BIN EDGE UTILITIES
# =============================================================================


# =============================================================================
# STEP 0 — INITIALIZATION
# =============================================================================

def step_0(data_train, data_test, y_train, y_test, n_timepoints, rng):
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

    return bin_edges, error_prev_step


# =============================================================================
# STEP 1 — RANDOM MERGING
# =============================================================================

def step_1(data_train, data_test, y_train, y_test,
           bin_edges, error_prev_step, rng):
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
                 bin_edges, merged_bins_history, error_prev_step, rng):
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
                bin_edges, merged_bins_history, error_prev_step, rng):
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
           iteration_id=None, split_round_save_dir=None):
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

    # Move/split data on GPU once, then precompute cumulative sums once.
    data_train_gpu, data_test_gpu = split_train_test_zero_mean_gpu(
        data,
        random_seed=RANDOM_SEED + iteration_id,
        test_size=TEST_SIZE_PER_CLASS,
        device=DEVICE
    )

    cumsum_train_gpu = precompute_time_cumsum(data_train_gpu)
    cumsum_test_gpu = precompute_time_cumsum(data_test_gpu)

    y_train_gpu = torch.as_tensor(y_train, dtype=torch.long, device=DEVICE)
    y_test_gpu = torch.as_tensor(y_test, dtype=torch.long, device=DEVICE)

    bin_edges, error = step_0(
        cumsum_train_gpu,
        cumsum_test_gpu,
        y_train_gpu,
        y_test_gpu,
        n_timepoints,
        rng
    )

    if iteration_id % 2 == 0:

        merged_bins_history, error = step_1(
            cumsum_train_gpu,
            cumsum_test_gpu,
            y_train_gpu,
            y_test_gpu,
            bin_edges,
            error,
            rng
        )

        merged_bins_history, error = step_2_right(
            cumsum_train_gpu,
            cumsum_test_gpu,
            y_train_gpu,
            y_test_gpu,
            bin_edges,
            merged_bins_history,
            error,
            rng
        )

        merged_bins_history, error = step_2_left(
            cumsum_train_gpu,
            cumsum_test_gpu,
            y_train_gpu,
            y_test_gpu,
            bin_edges,
            merged_bins_history,
            error,
            rng
        )

    else:

        merged_bins_history, error = step_1(
            cumsum_train_gpu,
            cumsum_test_gpu,
            y_train_gpu,
            y_test_gpu,
            bin_edges,
            error,
            rng
        )

        merged_bins_history, error = step_2_left(
            cumsum_train_gpu,
            cumsum_test_gpu,
            y_train_gpu,
            y_test_gpu,
            bin_edges,
            merged_bins_history,
            error,
            rng
        )

        merged_bins_history, error = step_2_right(
            cumsum_train_gpu,
            cumsum_test_gpu,
            y_train_gpu,
            y_test_gpu,
            bin_edges,
            merged_bins_history,
            error,
            rng
        )

    final_edges, final_error = step_3(
        cumsum_train_gpu,
        cumsum_test_gpu,
        y_train_gpu,
        y_test_gpu,
        bin_edges,
        merged_bins_history,
        error,
        rng,
        n_timepoints,
        iteration_id=iteration_id,
        split_round_save_dir=split_round_save_dir
    )

    print(
        f"\n[iteration {iteration_id}] DONE — "
        f"final edges: {final_edges}  final error: {final_error:.4f}"
    )

    return final_edges, final_error


# =============================================================================
# RUN FUNCTION
# =============================================================================

def run_integration_split_one_cluster_job(data, iteration_id, save_path):
    """
    Run exactly one split-merge iteration for one SLURM/cluster job.

    data shape: classes × trials × neurons × time
    """

    split_round_save_dir = os.path.splitext(save_path)[0] + "_split_rounds"

    final_edges, final_error = integration_split_pipeline(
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

    print(
        f"\n[iteration {iteration_id}] DONE — "
        f"edges: {final_edges}  error: {final_error:.4f}"
    )
    print(f"Results saved to {save_path}")

    return results


############################################################################################ for cluster
print("Arguments passed to the script:", sys.argv)

# Get the job array index
session_id = int(sys.argv[1])
br = sys.argv[2]

directory_name = sys.argv[3]
iteration_ID = int(sys.argv[4])
print('directory_name',directory_name)


# =============================================================================
# CONFIGURATION
# =============================================================================

RANDOM_SEED = 100 * iteration_ID

# For your 2-photon data, you said you want 15 test trials per class
TEST_SIZE_PER_CLASS = 10

# Logistic regression settings
MAX_ITER = 1000
C_REG = 0.1  # Kept for record; not used when WEIGHT_DECAY=0.0 / penalty=None.

# GPU logistic regression settings
# Your current uploaded script uses penalty=None, so WEIGHT_DECAY=0.0 matches that choice.
GPU_SOLVER = "lbfgs"       # "adamw" = usually faster; "lbfgs" = closer to sklearn lbfgs
TORCH_EPOCHS = 1000         # Increase to 500-1000 if accuracy is unstable
TORCH_LR = 1e-2
WEIGHT_DECAY = 0.0         # For L2 regularization, try values like 1e-4, 1e-3, 1e-2
EARLY_STOP_TOL = 1e-6

# Used only if GPU_SOLVER = "lbfgs"
LBFGS_LR = 1.0
LBFGS_HISTORY_SIZE = 10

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
Path = BIGDATA + '/Optimization_problem/Split_Merge/Gabors/'
#Path = '../Optimization_problem/Split_Merge/Gabors/'

Path = os.path.join(Path,str(session_id))
os.makedirs(Path, exist_ok=True)

path_br = os.path.join(Path, br)
os.makedirs(path_br, exist_ok=True)


path_Initial_Data = os.path.join(path_br, directory_name)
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

#data = data.reshape(data.shape[0],data.shape[1],data.shape[2],data.shape[3] // 5,5).sum(axis=-1)


# data = shuffle_spike_times_neuron_trial_independent(data,100*iteration_ID + 100)

num_neurons = data.shape[2]
############################################################################################

print(f"Processing brain region: {br}")

# Set random seed using task ID and iteration ID
seed = 100 * iteration_ID  # Ensure unique seed for each job
np.random.seed(seed)
rng = random.Random(seed)
# Define the base path and create directories
Path = BIGDATA + '/Optimization_problem/Split_Merge/Gabors/'  # Define your base path
#Path = '../Optimization_problem/Split_Merge/Gabors/'
Path = os.path.join(Path,str(session_id))
os.makedirs(Path, exist_ok=True)

path_br = os.path.join(Path, br)
os.makedirs(path_br, exist_ok=True)


path_to_save = os.path.join(path_br, 'NeuroPixel_data_Logistic_Regression_No_Penalty_Mean_keep_same_size_GPU')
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

