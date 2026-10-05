import os
import sys
import random
import numpy as np
import os
BIGDATA = os.environ.get("BIGDATA", os.path.expanduser("~/bigdata"))  # data root

print('beginning of dataset generation code')
print('Arguments passed to the script:', sys.argv)

# =============================================================================
# CONFIGURATION
# =============================================================================
INPUT_PATH = BIGDATA + '/Optimization_problem/IBL_Data/'
SAVE_ROOT = BIGDATA + '/Optimization_problem/IBL_Data_Fixed_Neurons/'

N_NEURONS_KEEP = 30
N_TRIALS_PER_CLASS_KEEP = 25
N_TOTAL_TRIALS_KEEP = 50

# One cluster job per:
#     (session_id, brain_region, classification_problem)
#
# Usage:
#     python make_ibl_fixed_30_random_neuron_sessions_50_trials.py SESSION_ID BR DIRECTORY_NAME
#
# Example:
#     python make_ibl_fixed_30_random_neuron_sessions_50_trials.py 0 HVA classification_0
if len(sys.argv) < 4:
    raise ValueError(
        'Usage: python make_ibl_fixed_30_random_neuron_sessions_50_trials.py '
        'SESSION_ID BR DIRECTORY_NAME'
    )

session_id = int(sys.argv[1])
br = sys.argv[2]
directory_name = sys.argv[3]


# =============================================================================
# IBL FIXED-DATASET LOADER / GENERATOR
# =============================================================================
def load_ibl_one_classification_fixed_30_50_trials(
    session_id,
    br,
    directory_name,
):
    """
    Load one IBL classification problem from:
        INPUT_PATH/<br>/session_<session_id>/<directory_name>/Data.npy

    Create random, non-overlapping generated sessions of 30 neurons.
    Example: 64 neurons -> floor(64/30)=2 generated sessions; leftover 4 ignored.

    For each generated session, enforce exactly:
        2 classes x 25 trials/class x 30 neurons x time

    Trials:
        - If a class has >=25 trials, randomly choose 25 without replacement.
        - If a class has <25 trials, keep all available trials and randomly repeat
          trials from the same class with replacement until it has 25 trials.

    Returns
    -------
    generated_datasets : list of tuples
        (generated_session_id, fixed_data, info)
    """
    path_session = os.path.join(INPUT_PATH, br, f'session_{session_id}')
    data_path = os.path.join(path_session, directory_name, 'Data.npy')

    if not os.path.exists(data_path):
        print(f'Missing file: {data_path}', flush=True)
        return []

    data = np.load(data_path)
    print(
        f'session={session_id}, br={br}, {directory_name}, original shape: {data.shape}',
        flush=True
    )

    if data.ndim != 4:
        raise RuntimeError(f'Expected 4D data for {data_path}, got shape {data.shape}')

    n_classes, n_trials, n_neurons, n_time = data.shape

    print(f'Number of classes: {n_classes}', flush=True)
    print(f'Number of trials per class before fixing: {n_trials}', flush=True)
    print(f'Total trials before fixing: {n_classes * n_trials}', flush=True)
    print(f'Number of neurons before random chunking: {n_neurons}', flush=True)

    if n_classes != 2:
        raise RuntimeError(
            f'Expected exactly 2 classes for {data_path}, got {n_classes} classes.'
        )

    if n_neurons < N_NEURONS_KEEP:
        print(
            f'Skipping session={session_id}, br={br}, {directory_name}: '
            f'only {n_neurons} neurons; need at least {N_NEURONS_KEEP}.',
            flush=True
        )
        return []

    if n_trials == 0:
        print(
            f'Skipping session={session_id}, br={br}, {directory_name}: zero trials available.',
            flush=True
        )
        return []

    # Reproducible randomness for this dataset-generation job.
    # No iteration_id is used here because this script is meant to run once.
    import zlib
    seed_string = f'{session_id}_{br}_{directory_name}'
    rng_seed = 1000 * session_id + (zlib.adler32(seed_string.encode('utf-8')) % 100000)
    rng = np.random.RandomState(rng_seed)

    num_generated_sessions = n_neurons // N_NEURONS_KEEP
    num_used_neurons = num_generated_sessions * N_NEURONS_KEEP

    # Random selection without replacement, then split into non-overlapping chunks.
    neuron_permutation = rng.permutation(n_neurons)
    used_neuron_indices = neuron_permutation[:num_used_neurons]

    print(f'Number of generated 30-neuron sessions from this original file: {num_generated_sessions}', flush=True)
    print(f'Number of neurons used total: {num_used_neurons}', flush=True)
    print(f'Number of leftover neurons ignored: {n_neurons - num_used_neurons}', flush=True)

    generated_datasets = []

    for generated_session_id in range(num_generated_sessions):
        neuron_start = generated_session_id * N_NEURONS_KEEP
        neuron_end = neuron_start + N_NEURONS_KEEP
        chosen_neuron_indices = used_neuron_indices[neuron_start:neuron_end]

        data_neuron_chunk = data[:, :, chosen_neuron_indices, :]

        fixed_classes = []
        trial_replacement_used = False

        for cls in range(n_classes):
            class_data = data_neuron_chunk[cls]

            if n_trials >= N_TRIALS_PER_CLASS_KEEP:
                chosen_trial_idx = rng.choice(
                    np.arange(n_trials),
                    size=N_TRIALS_PER_CLASS_KEEP,
                    replace=False,
                )
            else:
                trial_replacement_used = True
                n_extra = N_TRIALS_PER_CLASS_KEEP - n_trials
                repeated_idx = rng.choice(
                    np.arange(n_trials),
                    size=n_extra,
                    replace=True,
                )
                chosen_trial_idx = np.concatenate([np.arange(n_trials), repeated_idx])

            fixed_classes.append(class_data[chosen_trial_idx])

            print(
                f'generated_session={generated_session_id}, class {cls}: '
                f'original trials={n_trials}, fixed trials={len(chosen_trial_idx)}, '
                f'replacement_used={n_trials < N_TRIALS_PER_CLASS_KEEP}',
                flush=True
            )

        fixed_data = np.asarray(fixed_classes)

        if fixed_data.shape != (2, N_TRIALS_PER_CLASS_KEEP, N_NEURONS_KEEP, n_time):
            raise RuntimeError(
                'Fixed data has the wrong shape. '
                f'Expected {(2, N_TRIALS_PER_CLASS_KEEP, N_NEURONS_KEEP, n_time)}, '
                f'got {fixed_data.shape}'
            )

        info = {
            'session_id': int(session_id),
            'brain_region': br,
            'classification_problem': directory_name,
            'generated_session_id': int(generated_session_id),
            'rng_seed': int(rng_seed),
            'original_n_neurons': int(n_neurons),
            'num_generated_sessions': int(num_generated_sessions),
            'leftover_neurons_ignored': int(n_neurons - num_used_neurons),
            'trial_replacement_used': bool(trial_replacement_used),
            'data_shape': tuple(int(x) for x in fixed_data.shape),
        }

        print(
            f'Generated session {generated_session_id}: fixed data shape {fixed_data.shape}; '
            f'neurons selected randomly without replacement.',
            flush=True
        )

        generated_datasets.append((generated_session_id, fixed_data, info))

    return generated_datasets


def save_fixed_ibl_data(data, info):
    """
    Save one 30-neuron chunk as its own generated session folder.

    IMPORTANT:
    The older version saved like this:
        .../<br>/session_<original_session>/<classification>/generated_session_<k>/...

    That technically saved multiple chunks, but it looked like only one session
    because there was still only one top-level session folder per original session.

    This version saves like this instead:
        .../<br>/session_<original_session>_generated_<k>/<classification>/Data.npy

    Therefore, if an original session has 64 neurons, you will see two separate
    session folders:
        session_<original_session>_generated_0
        session_<original_session>_generated_1
    """
    generated_session_name = (
        f"session_{info['session_id']}_generated_{info['generated_session_id']}"
    )

    fixed_data_dir = os.path.join(
        SAVE_ROOT,
        info['brain_region'],
        generated_session_name,
        info['classification_problem']
    )
    os.makedirs(fixed_data_dir, exist_ok=True)

    npy_path = os.path.join(fixed_data_dir, 'Data.npy')
    np.save(npy_path, data)

    info_path = os.path.join(fixed_data_dir, 'info.txt')
    with open(info_path, 'w') as f:
        for key, value in info.items():
            f.write(f'{key}: {value}\n')
        f.write(f'generated_session_folder: {generated_session_name}\n')

    print(f'Saved fixed data: {npy_path}', flush=True)
    print(f'Saved info file: {info_path}', flush=True)
    return npy_path


# =============================================================================
# MAIN
# =============================================================================
def main():
    print('=' * 90, flush=True)
    print(
        f'Making fixed dataset: session={session_id}, br={br}, '
        f'classification={directory_name}',
        flush=True
    )
    print('=' * 90, flush=True)

    seed = 1000 * session_id
    np.random.seed(seed)
    random.seed(seed)

    generated_datasets = load_ibl_one_classification_fixed_30_50_trials(
        session_id=session_id,
        br=br,
        directory_name=directory_name
    )

    if len(generated_datasets) == 0:
        print('No fixed datasets were generated. Exiting.', flush=True)
        sys.exit(0)

    for generated_session_id, data, info in generated_datasets:
        save_fixed_ibl_data(data=data, info=info)

    print(f'successful: saved {len(generated_datasets)} generated 30-neuron sessions', flush=True)


if __name__ == '__main__':
    main()
