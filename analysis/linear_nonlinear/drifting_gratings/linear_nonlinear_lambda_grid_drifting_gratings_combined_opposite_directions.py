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

# We combine opposite directions as the same orientation axis:
#   0 with 180, 45 with 225, 90 with 270, 135 with 315
# This gives 4 orientation axes per frequency.
CLASS0_ORIENTATIONS = [0, 45, 90, 135]
CLASS1_ORIENTATIONS = [180, 225, 270, 315]
ORIENTATION_AXES = [0, 45, 90, 135]


def resolve_directory_name(directory_name, class_id):
    """
    Allows either a literal directory name or a template.

    Examples:
        Initial_Data_class_0
        Initial_Data_class_{class_id}
    """
    if "{class_id}" in directory_name:
        return directory_name.format(class_id=class_id)
    return directory_name


def make_combined_orientation_U_for_frequency(frequency, n_trials_combined):
    """
    Build U for one frequency after combining opposite directions.

    Output shape:
        (4, n_trials_combined, 2)

    Feature 0 = temporal frequency
    Feature 1 = orientation-axis / 45.0

    Example for frequency=1:
        row 0: 0/180 deg   -> [1, 0]
        row 1: 45/225 deg  -> [1, 1]
        row 2: 90/270 deg  -> [1, 2]
        row 3: 135/315 deg -> [1, 3]
    """
    U_freq = []

    for orientation_axis in ORIENTATION_AXES:
        U_ori = np.column_stack([
            np.full(n_trials_combined, float(frequency)),
            np.full(n_trials_combined, float(orientation_axis) / 45.0),
        ])
        U_freq.append(U_ori)

    return np.asarray(U_freq, dtype=float)


def load_drifting_gratings_data_and_U_combined_opposite_directions(
    base_data_path,
    br,
    session_id,
    directory_name_template,
    frequencies=None,
    crop_start=None,
    crop_end=None,
):
    """
    Load drifting-gratings data and combine class_0 and class_1 so opposite
    directions become the same orientation axis.

    Original saved files per frequency:
        class_0 data shape: (4, 15, neurons, time)
            directions: 0, 45, 90, 135
        class_1 data shape: (4, 15, neurons, time)
            directions: 180, 225, 270, 315

    Combined output per frequency:
        data_freq_combined shape: (4, 30, neurons, time)
            row 0: trials from 0 and 180 degrees
            row 1: trials from 45 and 225 degrees
            row 2: trials from 90 and 270 degrees
            row 3: trials from 135 and 315 degrees

    After concatenating 5 frequencies:
        data shape: (20, 30, neurons, time)
        U shape:    (20, 30, 2)

    If a frequency is missing either class_0 or class_1, that frequency is skipped.
    """
    if frequencies is None:
        frequencies = LIST_OF_FREQUENCIES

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

    class0_dir = resolve_directory_name(directory_name_template, 0)
    class1_dir = resolve_directory_name(directory_name_template, 1)

    for frequency in frequencies:
        data_path_0 = os.path.join(
            interval_path,
            f"frequency_{frequency}",
            class0_dir,
            "Data.npz",
        )

        data_path_1 = os.path.join(
            interval_path,
            f"frequency_{frequency}",
            class1_dir,
            "Data.npz",
        )

        if not os.path.isfile(data_path_0):
            print(f"Skipping frequency {frequency}: missing class_0 file: {data_path_0}")
            skipped_frequencies.append(frequency)
            continue

        if not os.path.isfile(data_path_1):
            print(f"Skipping frequency {frequency}: missing class_1 file: {data_path_1}")
            skipped_frequencies.append(frequency)
            continue

        data0 = np.load(data_path_0, allow_pickle=True)["data"]
        data1 = np.load(data_path_1, allow_pickle=True)["data"]

        if crop_start is not None or crop_end is not None:
            data0 = data0[:, :, :, crop_start:crop_end]
            data1 = data1[:, :, :, crop_start:crop_end]

        if data0.ndim != 4 or data1.ndim != 4:
            raise ValueError(
                f"Expected both class arrays to be 4D. "
                f"Got class_0 {data0.shape}, class_1 {data1.shape}."
            )

        if data0.shape[0] != 4 or data1.shape[0] != 4:
            raise ValueError(
                f"Expected first dimension = 4 directions per class. "
                f"Got class_0 {data0.shape}, class_1 {data1.shape}."
            )

        if data0.shape[2:] != data1.shape[2:]:
            raise ValueError(
                f"class_0 and class_1 neuron/time shapes do not match for frequency {frequency}: "
                f"class_0 {data0.shape}, class_1 {data1.shape}."
            )

        # Pair directions by index:
        #   data0[0] = 0   with data1[0] = 180
        #   data0[1] = 45  with data1[1] = 225
        #   data0[2] = 90  with data1[2] = 270
        #   data0[3] = 135 with data1[3] = 315
        combined_orientation_blocks = []
        for ori_idx in range(4):
            combined_trials = np.concatenate(
                [data0[ori_idx], data1[ori_idx]],
                axis=0,
            )
            combined_orientation_blocks.append(combined_trials)

        data_freq_combined = np.stack(combined_orientation_blocks, axis=0)

        n_orientations, n_trials_combined, n_neurons, n_time_points = data_freq_combined.shape
        if n_orientations != 4:
            raise RuntimeError(f"Expected 4 combined orientations, got {n_orientations}.")

        U_freq = make_combined_orientation_U_for_frequency(
            frequency=frequency,
            n_trials_combined=n_trials_combined,
        )

        data_blocks.append(data_freq_combined)
        U_blocks.append(U_freq)
        used_frequencies.append(frequency)

        print(
            f"Loaded and combined frequency {frequency}: "
            f"class_0 {data0.shape}, class_1 {data1.shape}, "
            f"combined data {data_freq_combined.shape}, U {U_freq.shape}"
        )
        print("U_freq[:, 0, :] =")
        print(U_freq[:, 0, :])

    if len(data_blocks) == 0:
        raise FileNotFoundError(
            f"No usable frequencies found under {interval_path}. "
            f"Tried frequencies: {frequencies}. "
            f"class_0 dir={class0_dir}, class_1 dir={class1_dir}"
        )

    data = np.concatenate(data_blocks, axis=0)
    U = np.concatenate(U_blocks, axis=0)

    print("Used frequencies:", used_frequencies)
    print("Skipped frequencies:", skipped_frequencies)
    print(f"Final combined data shape: {data.shape}")
    print(f"Final combined U shape: {U.shape}")
    print("Final U[:, 0, :] =")
    print(U[:, 0, :])

    return data, U, used_frequencies, skipped_frequencies

# --------------------------------------------------
# Main analysis function
# --------------------------------------------------


# --------------------------------------------------
# Script entry point
# --------------------------------------------------
def main():
    print("Arguments passed to the script:", sys.argv)

    if len(sys.argv) < 6:
        raise ValueError(
            "Usage: python linear_nonlinear_lambda_grid_drifting_gratings_combined_opposite_directions.py "
            "<session_id> <br> <directory_name_template> <bin_size> <iteration_id>\n\n"
            "Example:\n"
            "  python linear_nonlinear_lambda_grid_drifting_gratings_combined_opposite_directions.py "
            "0 HVA Initial_Data_class_{class_id} 10 0"
        )

    session_id = int(sys.argv[1])
    br = sys.argv[2]
    directory_name_template = sys.argv[3]
    bin_size = int(sys.argv[4])
    iteration_id = int(sys.argv[5])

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

    # After combining opposite directions, each condition has 30 trials.
    # Use 10 test trials and 20 training trials by default.
    test_size = 10
    rel_sigma = 0.1

    base_data_path = BIGDATA + "/Optimization_problem/Split_Merge/drifting_gratings_fixed_neurons"

    save_root = (
        BIGDATA + "/Optimization_problem/Analysis/Neuropixel_Allen_drifting_gratings/"
        "linear_nonlinear_lambda_grid_combined_opposite_directions_350_ms_interval/"
    )

    data, U, used_frequencies, skipped_frequencies = (
        load_drifting_gratings_data_and_U_combined_opposite_directions(
            base_data_path=base_data_path,
            br=br,
            session_id=session_id,
            directory_name_template=directory_name_template,
            frequencies=LIST_OF_FREQUENCIES,
            crop_start=200,
            crop_end=550,
        )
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
        "combined_opposite_directions",
        f"bin_{bin_size}",
    )
    os.makedirs(path_new, exist_ok=True)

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
