import os
import sys
import glob
import numpy as np
from scipy.optimize import minimize
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../..')))
from integration_split.linear_nonlinear_utils import (
    r2_from_pred,
    fit_uvar_one_lag,
    predict_uvar,
    fit_mmse_stim_to_neural,
    predict_mmse_stim_to_neural,
    fit_linear_fusion,
    predict_linear_fusion,
    fit_dual_rational_gated_fusion,
    predict_dual_rational_gated_fusion,
    run_one_repetition_metrics_both,
)
import os
BIGDATA = os.environ.get("BIGDATA", os.path.expanduser("~/bigdata"))  # data root


# --------------------------------------------------
# Basic metrics
# --------------------------------------------------


# --------------------------------------------------
# One-lag univariate AR model
# --------------------------------------------------


# --------------------------------------------------
# Stimulus-to-neural nonlinear MMSE model
# --------------------------------------------------


# --------------------------------------------------
# Linear fusion
# --------------------------------------------------


# --------------------------------------------------
# Regularized residual dual-gated fusion
# --------------------------------------------------


# --------------------------------------------------
# Drifting-gratings data and U helpers
# --------------------------------------------------
LIST_OF_FREQUENCIES = [1, 2, 4, 8, 15]

# Default orientation groups used by the U generator.
# class_0: orientation 0,45,90,135
# class_1: orientation 180,225,270,315
DICT_CLASS = {
    "class_0": [0, 45, 90, 135],
    "class_1": [180, 225, 270, 315],
}


def resolve_directory_name(directory_name, class_id):
    """
    Allows either a literal directory name or a template.

    Examples:
        Initial_Data_class_0
        Initial_Data_class_{class_id}
        Initial_Data_group_{class_id}_classes
    """
    if "{class_id}" in directory_name:
        return directory_name.format(class_id=class_id)
    return directory_name


def make_drifting_gratings_U_for_frequency(frequency, orientations, n_trials):
    """
    Build U for one frequency and one class group.

    Output shape for one frequency:
        (n_orientations, n_trials, 2)

    Feature 0 = temporal frequency
    Feature 1 = orientation / 45.0

    So for class_0 and frequency 1, rows correspond to:
        (1, 0/45), (1, 45/45), (1, 90/45), (1, 135/45)
    """
    U_freq = []
    for orientation in orientations:
        U_ori = np.column_stack([
            np.full(n_trials, float(frequency)),
            np.full(n_trials, float(orientation) / 45.0),
        ])
        U_freq.append(U_ori)
    return np.asarray(U_freq, dtype=float)


def load_drifting_gratings_data_and_U(
    base_data_path,
    br,
    session_id,
    directory_name,
    class_id,
    frequencies=None,
    crop_start=None,
    crop_end=None,
):
    """
    Load drifting-gratings fixed-neuron data for one super-class, concatenating
    available frequencies in the requested order.

    Expected data path for each frequency:
        base_data_path / br / session_<session_id> / interval_minus250_500 /
        frequency_<frequency> / directory_name / Data.npz

    Expected loaded data shape per frequency:
        (n_orientations, n_trials, n_neurons, n_time_points)

    For each class_id, this concatenates frequencies along axis 0:
        class_0 with 5 frequencies and 4 orientations -> (20, 15, n_neurons, T)
        U -> (20, 15, 2)

    If a frequency is missing, both the data block and matching U block are skipped.
    """
    if frequencies is None:
        frequencies = LIST_OF_FREQUENCIES

    class_key = f"class_{class_id}"
    if class_key not in DICT_CLASS:
        raise ValueError(f"Unknown class_id={class_id}. Available keys: {sorted(DICT_CLASS)}")

    orientations = DICT_CLASS[class_key]
    data_blocks = []
    U_blocks = []
    used_frequencies = []
    skipped_frequencies = []

    interval_path = os.path.join(
        base_data_path,
        br,
        f"session_{session_id}",
        "interval_minus250_500",
    )

    real_directory_name = resolve_directory_name(directory_name, class_id)

    for frequency in frequencies:
        data_path = os.path.join(
            interval_path,
            f"frequency_{frequency}",
            real_directory_name,
            "Data.npz",
        )

        if not os.path.isfile(data_path):
            print(f"Skipping missing frequency {frequency}: {data_path}")
            skipped_frequencies.append(frequency)
            continue

        loaded = np.load(data_path, allow_pickle=True)
        data_freq = loaded["data"]

        if crop_start is not None or crop_end is not None:
            data_freq = data_freq[:, :, :, crop_start:crop_end]

        if data_freq.ndim != 4:
            raise ValueError(
                f"Expected data with 4 dimensions (classes,trials,neurons,time), "
                f"got {data_freq.shape} from {data_path}"
            )

        n_classes_freq, n_trials, n_neurons, n_time_points = data_freq.shape

        if n_classes_freq != len(orientations):
            raise ValueError(
                f"For {class_key}, expected {len(orientations)} orientation classes "
                f"{orientations}, but data from {data_path} has first dimension "
                f"{n_classes_freq}."
            )

        U_freq = make_drifting_gratings_U_for_frequency(
            frequency=frequency,
            orientations=orientations,
            n_trials=n_trials,
        )

        data_blocks.append(data_freq)
        U_blocks.append(U_freq)
        used_frequencies.append(frequency)

        print(
            f"Loaded frequency {frequency}: data shape={data_freq.shape}, "
            f"U shape={U_freq.shape}, path={data_path}"
        )

    if len(data_blocks) == 0:
        raise FileNotFoundError(
            f"No usable frequencies found under {interval_path} with directory "
            f"{real_directory_name}. Tried frequencies: {frequencies}"
        )

    data = np.concatenate(data_blocks, axis=0)
    U = np.concatenate(U_blocks, axis=0)

    print("Used frequencies:", used_frequencies)
    print("Skipped frequencies:", skipped_frequencies)
    print(f"Concatenated data shape: {data.shape}")
    print(f"Concatenated U shape: {U.shape}")

    return data, U, used_frequencies, skipped_frequencies

# --------------------------------------------------
# Main analysis function
# --------------------------------------------------


# --------------------------------------------------
# Script entry point
# --------------------------------------------------
def main():
    print("Arguments passed to the script:", sys.argv)

    if len(sys.argv) < 7:
        raise ValueError(
            "Usage: python linear_nonlinear_lambda_grid_drifting_gratings_correct_U.py "
            "<session_id> <br> <directory_name> <class_id|all> <bin_size> <iteration_id>\n\n"
            "Examples:\n"
            "  python linear_nonlinear_lambda_grid_drifting_gratings_correct_U.py "
            "757216464 VISp Initial_Data_class_{class_id} all 10 0\n"
            "  python linear_nonlinear_lambda_grid_drifting_gratings_correct_U.py "
            "757216464 VISp Initial_Data_class_0 0 10 0"
        )

    session_id = int(sys.argv[1])
    br = sys.argv[2]
    directory_name = sys.argv[3]
    class_arg = sys.argv[4]
    bin_size = int(sys.argv[5])
    iteration_id = int(sys.argv[6])

    if class_arg.lower() == "all":
        class_ids = [0, 1]
    else:
        class_ids = [int(class_arg)]

    lambda_grid = np.array([
        0.0,
        1e-8,
        1e-7,
        1e-6,
        1e-5,
        1e-4,
        1e-3,
        1e-2,
        1e-1,
        1.0,
        10.0,
        1e2,
        1e3,
        1e6,
        1e9,
    ])

    test_size = 5
    rel_sigma = 0.1

    base_data_path = BIGDATA + "/Optimization_problem/Split_Merge/drifting_gratings_fixed_neurons"

    save_root = (
        BIGDATA + "/Optimization_problem/Analysis/Neuropixel_Allen_drifting_gratings/"
        "linear_nonlinear_lambda_grid_best_test_no_oof_350_ms_interval/"
    )

    for class_id in class_ids:
        print("\n" + "=" * 80)
        print(f"Running class_{class_id}")
        print("=" * 80)

        data, U, used_frequencies, skipped_frequencies = load_drifting_gratings_data_and_U(
            base_data_path=base_data_path,
            br=br,
            session_id=session_id,
            directory_name=directory_name,
            class_id=class_id,
            frequencies=LIST_OF_FREQUENCIES,
            crop_start=200,
            crop_end=550,
        )

        n_classes, n_trials, n_neurons, n_time_points = data.shape
        print(
            f"Final data shape: {data.shape}; U shape: {U.shape}; "
            f"n_systems={n_time_points - 2 * bin_size + 1}"
        )

        path_new = os.path.join(
            save_root,
            br,
            str(session_id),
            f"class_{class_id}",
            f"bin_{bin_size}",
        )
        os.makedirs(path_new, exist_ok=True)

        # Save frequency bookkeeping so later you know which frequency blocks were used.
        np.save(os.path.join(path_new, "USED_FREQUENCIES.npy"), np.asarray(used_frequencies))
        np.save(os.path.join(path_new, "SKIPPED_FREQUENCIES.npy"), np.asarray(skipped_frequencies))
        np.save(os.path.join(path_new, "U_CONCATENATED.npy"), U)

        run_one_repetition_metrics_both(
            data=data,
            U=U,
            path_new=path_new,
            iteration_id=iteration_id,
            bin_size=bin_size,
            split_seed=10 * iteration_id,
            test_size=test_size,
            rel_sigma=rel_sigma,
            lambda_grid=lambda_grid,
        )


if __name__ == "__main__":
    main()
