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
# Data and U helpers
# --------------------------------------------------
def make_stimulus_id_U(data):
    """
    Natural scenes do not need U.npy.
    Here U is simply the stimulus/class id.

    Output shape: (n_classes, n_trials, 1)
    """
    n_classes, n_trials = data.shape[:2]
    U = np.zeros((n_classes, n_trials, 1), dtype=float)
    for cls in range(n_classes):
        U[cls, :, 0] = float(cls)
    return U


def load_natural_scenes_data(base_data_path, br, generated_session_name, crop_start=None, crop_end=None):
    """
    Expected fixed-neuron natural-scenes structure:
        base_data_path / br / generated_session_name / Initial_Data_* / Data.npz

    Example:
        ../../bigdata/Optimization_problem/Split_Merge/natural_scenes_fixed_neurons/VISp/session_0/Initial_Data_group_0_classes/Data.npz
    """
    session_path = os.path.join(base_data_path, br, generated_session_name)
    data_files = sorted(glob.glob(os.path.join(session_path, "Initial_Data_*", "Data.npz")))

    if len(data_files) == 0:
        raise FileNotFoundError(f"No Data.npz files found under: {session_path}/Initial_Data_*/Data.npz")

    data_list = []
    for data_path in data_files:
        loaded = np.load(data_path, allow_pickle=True)
        data_loaded = loaded["data"]
        data_list.extend(data_loaded)
        print(f"Loaded {data_path}; shape={data_loaded.shape}")

    data = np.asarray(data_list)

    if crop_start is not None or crop_end is not None:
        data = data[:, :, :, crop_start:crop_end]

    return data


# --------------------------------------------------
# Main analysis function
# --------------------------------------------------


# --------------------------------------------------
# Script entry point
# --------------------------------------------------
def main():
    print("Arguments passed to the script:", sys.argv)

    session_id = int(sys.argv[1])
    br = sys.argv[2]
    bin_size = int(sys.argv[3])
    iteration_id = int(sys.argv[4])

    generated_session_name = f"session_{session_id}"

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

    test_size = 10
    rel_sigma = 0.1

    base_data_path = BIGDATA + "/Optimization_problem/Split_Merge/natural_scenes_fixed_neurons"

    data = load_natural_scenes_data(
        base_data_path=base_data_path,
        br=br,
        generated_session_name=generated_session_name,
        crop_start=None,
        crop_end=None,
    )

    U = make_stimulus_id_U(data)

    n_classes, n_trials, n_neurons, n_time_points = data.shape
    print(
        f"Final data shape: {data.shape}; U shape: {U.shape}; "
        f"n_systems={n_time_points - 2 * bin_size + 1}"
    )

    save_root = BIGDATA + "/Optimization_problem/Analysis/Neuropixel_Allen_natural_scenes/linear_nonlinear_lambda_grid_best_test_no_oof/"
    path_new = os.path.join(
        save_root,
        str(session_id),
        br,
        generated_session_name,
        f"bin_{bin_size}",
    )
    os.makedirs(path_new, exist_ok=True)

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
