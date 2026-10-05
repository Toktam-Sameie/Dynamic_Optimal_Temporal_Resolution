import os
import sys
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
    predict_dual_rational_gated_fusion,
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
def fit_dual_rational_gated_fusion(
    y_ar_train,
    y_mmse_train,
    y_true_train,
    lambda_l2=1e-3,
    regularize_intercept=True,
):
    """
    Residual model:
        residual_hat = alpha*ar + beta*mm + c

    where:
        alpha = x_alpha / (1 + |x_alpha|)
        beta  = x_beta  / (1 + |x_beta|)

    This gate has the useful property that if all parameters go to zero,
    then residual_hat goes to zero.
    """
    y_ar_train = np.asarray(y_ar_train, dtype=float)
    y_mmse_train = np.asarray(y_mmse_train, dtype=float)
    y_true_train = np.asarray(y_true_train, dtype=float)

    if not (y_ar_train.shape == y_mmse_train.shape == y_true_train.shape):
        raise ValueError("AR, MMSE, and target arrays must have the same shape.")

    _, n_neurons = y_true_train.shape
    params = np.zeros((n_neurons, 7))

    eps = 1e-8

    def rational_gate(x):
        return x / (1.0 + np.abs(x) + eps)

    def l2_penalty(p):
        if regularize_intercept:
            return np.sum(p ** 2)
        return np.sum(p[:-1] ** 2)

    bounds = [
        (-5.0, 5.0),  # wa_ar
        (-5.0, 5.0),  # wa_mm
        (-5.0, 5.0),  # ba
        (-5.0, 5.0),  # wb_ar
        (-5.0, 5.0),  # wb_mm
        (-5.0, 5.0),  # bb
        (-5.0, 5.0),  # c
    ]

    x0 = np.zeros(7)

    for k in range(n_neurons):
        ar = y_ar_train[:, k]
        mm = y_mmse_train[:, k]
        yt = y_true_train[:, k]

        def loss(p):
            wa_ar, wa_mm, ba, wb_ar, wb_mm, bb, c = p

            x_alpha = wa_ar * ar + wa_mm * mm + ba
            alpha = rational_gate(x_alpha)

            x_beta = wb_ar * ar + wb_mm * mm + bb
            beta = rational_gate(x_beta)

            yhat = alpha * ar + beta * mm + c

            mse = np.mean((yt - yhat) ** 2)
            reg = lambda_l2 * l2_penalty(p)
            return mse + reg

        res = minimize(
            loss,
            x0=x0,
            method="L-BFGS-B",
            #bounds=bounds,
            options={
                "maxiter": 1000,
                "ftol": 1e-10,
                "gtol": 1e-7,
                "maxls": 50,
            },
        )

        params[k] = res.x

    return {
        "params": params,
        "lambda_l2": lambda_l2,
        "regularize_intercept": regularize_intercept,
    }


# --------------------------------------------------
# Main analysis function
# --------------------------------------------------
def run_one_repetition_metrics_both(
    data,
    split_seed,
    test_size=10,
    rel_sigma=0.01,
    lambda_grid=None,
):
    path_iter = os.path.join(path_new, str(iteration_id))
    os.makedirs(path_iter, exist_ok=True)

    if lambda_grid is None:
        lambda_grid = np.array([0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0])
    else:
        lambda_grid = np.asarray(lambda_grid, dtype=float)

    data = np.asarray(data)
    U_array = np.asarray(U)

    n_classes, n_trials, n_neurons, n_time_points = data.shape
    n_features = U_array.shape[-1]

    if U_array.shape[:2] != (n_classes, n_trials):
        raise ValueError(
            f"U must have shape (n_classes, n_trials, n_features). "
            f"Got U shape {U_array.shape}, data shape {data.shape}."
        )

    if test_size >= n_trials:
        raise ValueError("test_size must be smaller than number of trials per class.")

    if n_time_points < 2 * bin_size:
        raise ValueError(
            f"n_time_points must be at least 2*bin_size. "
            f"Got n_time_points={n_time_points}, bin_size={bin_size}."
        )

    train_size = n_trials - test_size
    rng = np.random.RandomState(split_seed)

    train = np.empty((n_classes, train_size, n_neurons, n_time_points), dtype=data.dtype)
    test = np.empty((n_classes, test_size, n_neurons, n_time_points), dtype=data.dtype)

    U_train = np.empty((n_classes, train_size, n_features), dtype=U_array.dtype)
    U_test = np.empty((n_classes, test_size, n_features), dtype=U_array.dtype)

    for cls in range(n_classes):
        perm = rng.permutation(n_trials)
        test_idx = perm[:test_size]
        train_idx = perm[test_size:]

        train[cls] = data[cls, train_idx]
        test[cls] = data[cls, test_idx]

        U_train[cls] = U_array[cls, train_idx]
        U_test[cls] = U_array[cls, test_idx]

    train_flat_raw = train.reshape(-1, n_neurons, n_time_points)
    test_flat_raw = test.reshape(-1, n_neurons, n_time_points)

    U_train_flat = U_train.reshape(-1, n_features)
    U_test_flat = U_test.reshape(-1, n_features)

    n_systems = n_time_points - 2 * bin_size + 1

    AR = []
    MMSE = []
    FUSION_LINEAR = []
    FUSION_GATED_BEST = []
    BEST_LAMBDA = []
    FUSION_GATED_ALL_LAMBDAS = []

    for sys_idx in range(n_systems):
        X_in_train_window = train_flat_raw[:, :, sys_idx : sys_idx + bin_size]
        X_in_test_window = test_flat_raw[:, :, sys_idx : sys_idx + bin_size]

        X_out_train_window = train_flat_raw[:, :, sys_idx + bin_size : sys_idx + 2 * bin_size]
        X_out_test_window = test_flat_raw[:, :, sys_idx + bin_size : sys_idx + 2 * bin_size]

        X_in_train_raw = X_in_train_window.sum(axis=-1)
        X_in_test_raw = X_in_test_window.sum(axis=-1)

        X_out_train_raw = X_out_train_window.sum(axis=-1)
        X_out_test_raw = X_out_test_window.sum(axis=-1)

        train_mean_in = np.mean(X_in_train_raw, axis=0, keepdims=True)
        train_mean_out = np.mean(X_out_train_raw, axis=0, keepdims=True)

        X_in_train_c = X_in_train_raw - train_mean_in
        X_in_test_c = X_in_test_raw - train_mean_in

        X_out_train_c = X_out_train_raw - train_mean_out

        # ---------------- AR ----------------
        A = fit_uvar_one_lag(X_in_train_c, X_out_train_c)
        y_pred_train_ar = predict_uvar(X_in_train_c, A) + train_mean_out
        y_pred_test_ar = predict_uvar(X_in_test_c, A) + train_mean_out

        R2_AR = r2_from_pred(X_out_test_raw, y_pred_test_ar)
        AR.append(R2_AR)

        # ---------------- MMSE ----------------
        mmse_model = fit_mmse_stim_to_neural(
            U_train_flat,
            X_out_train_c,
            rel_sigma=rel_sigma,
        )

        y_pred_train_mmse = predict_mmse_stim_to_neural(U_train_flat, mmse_model) + train_mean_out
        y_pred_test_mmse = predict_mmse_stim_to_neural(U_test_flat, mmse_model) + train_mean_out

        R2_MMSE = r2_from_pred(X_out_test_raw, y_pred_test_mmse)
        MMSE.append(R2_MMSE)

        # ---------------- Linear fusion ----------------
        fusion_lin = fit_linear_fusion(
            y_pred_train_ar,
            y_pred_train_mmse,
            X_out_train_raw,
        )

        y_pred_train_fusion_lin = predict_linear_fusion(
            y_pred_train_ar,
            y_pred_train_mmse,
            fusion_lin,
        )

        y_pred_test_fusion_lin = predict_linear_fusion(
            y_pred_test_ar,
            y_pred_test_mmse,
            fusion_lin,
        )

        R2_FUSION_LINEAR = r2_from_pred(X_out_test_raw, y_pred_test_fusion_lin)
        FUSION_LINEAR.append(R2_FUSION_LINEAR)

        # ---------------- Lambda sweep for residual gated fusion ----------------
        residual_train_for_gated = X_out_train_raw - y_pred_train_fusion_lin

        r2_all_lambdas = []
        pred_all_lambdas = []

        for lambda_l2 in lambda_grid:
            fusion_gated = fit_dual_rational_gated_fusion(
                y_pred_train_ar,
                y_pred_train_mmse,
                residual_train_for_gated,
                lambda_l2=lambda_l2,
                regularize_intercept=True,
            )

            y_pred_test_gated_residual = predict_dual_rational_gated_fusion(
                fusion_gated,
                y_pred_test_ar,
                y_pred_test_mmse,
            )

            y_pred_test_fusion_gated = y_pred_test_fusion_lin + y_pred_test_gated_residual
            R2_FUSION_GATED = r2_from_pred(X_out_test_raw, y_pred_test_fusion_gated)

            r2_all_lambdas.append(R2_FUSION_GATED)
            pred_all_lambdas.append(y_pred_test_fusion_gated)

        r2_all_lambdas = np.asarray(r2_all_lambdas, dtype=float)
        best_lambda_idx = int(np.nanargmax(r2_all_lambdas))

        BEST_LAMBDA.append(lambda_grid[best_lambda_idx])
        FUSION_GATED_BEST.append(r2_all_lambdas[best_lambda_idx])
        FUSION_GATED_ALL_LAMBDAS.append(r2_all_lambdas)

        print(
            f"sys_idx={sys_idx}, "
            f"linear={R2_FUSION_LINEAR:.4f}, "
            f"best_gated={r2_all_lambdas[best_lambda_idx]:.4f}, "
            f"best_lambda={lambda_grid[best_lambda_idx]}"
        )

    np.save(os.path.join(path_iter, "AR.npy"), np.array(AR))
    np.save(os.path.join(path_iter, "MMSE.npy"), np.array(MMSE))
    np.save(os.path.join(path_iter, "FUSION_LINEAR.npy"), np.array(FUSION_LINEAR))
    np.save(os.path.join(path_iter, "FUSION_GATED_BEST.npy"), np.array(FUSION_GATED_BEST))
    np.save(os.path.join(path_iter, "BEST_LAMBDA.npy"), np.array(BEST_LAMBDA))
    np.save(os.path.join(path_iter, "FUSION_GATED_ALL_LAMBDAS.npy"), np.array(FUSION_GATED_ALL_LAMBDAS))
    np.save(os.path.join(path_iter, "LAMBDA_GRID.npy"), np.array(lambda_grid))

    return


# --------------------------------------------------
# Script arguments
# --------------------------------------------------
print("Arguments passed to the script:", sys.argv)

session_id = int(sys.argv[1])
br = sys.argv[2]
bin_size = int(sys.argv[3])
iteration_id = int(sys.argv[4])

# You can edit this grid directly.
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

n_repeats = 50
test_size = 10
rel_sigma = 0.1


# --------------------------------------------------
# Load U
# --------------------------------------------------
Path = BIGDATA + "/Optimization_problem/Split_Merge/"
Path = os.path.join(Path, "Q_Q_thr")
os.makedirs(Path, exist_ok=True)

Path = os.path.join(Path, "Gabors")
os.makedirs(Path, exist_ok=True)

Path_session = os.path.join(Path, str(757216464))
os.makedirs(Path_session, exist_ok=True)

path_br = os.path.join(Path_session, br)
os.makedirs(path_br, exist_ok=True)

path_class = os.path.join(path_br, "linear_nonlinear_sweeping_window")
os.makedirs(path_class, exist_ok=True)

#U = np.load(os.path.join(path_class, f"U_{bin_size}.npy"), allow_pickle=True)
U = np.load(os.path.join(path_class, f"U.npy"), allow_pickle=True)

# --------------------------------------------------
# Load data
# --------------------------------------------------
Path = BIGDATA + "/Optimization_problem/Split_Merge/Gabors_fixed_neurons/"
#Path = os.path.join(Path, str(session_id))
#os.makedirs(Path, exist_ok=True)

Path = os.path.join(Path, br)
os.makedirs(Path, exist_ok=True)

Path = os.path.join(Path, f"session_{session_id}")
os.makedirs(Path, exist_ok=True)

data = []
for ii in range(3):
    for jj in range(3):
        path_Initial_Data = os.path.join(Path, f"Initial_Data_{ii}_{jj}_order_classes")
        os.makedirs(path_Initial_Data, exist_ok=True)

        data_path = os.path.join(path_Initial_Data, "Data.npz")
        loaded = np.load(data_path)
        data_loaded = loaded["data"]
        data.extend(data_loaded)

data = np.array(data)
data = data[:, :, :, 249 - 25 : 249 + 275]

n_classes, n_trials, n_neurons, n_time_points = data.shape
n_systems = n_time_points - 2 * bin_size + 1
number_of_dynamical_models = n_systems


# --------------------------------------------------
# Save path
# --------------------------------------------------
Path = BIGDATA + "/Optimization_problem/Analysis/Neuropixel_Allen_gabor/linear_nonlinear_lambda_grid_best_test_no_oof/"

Path = os.path.join(Path, br)
os.makedirs(Path, exist_ok=True)

Path = os.path.join(Path, f"session_{session_id}")
os.makedirs(Path, exist_ok=True)

path_new = os.path.join(Path, f"bin_{bin_size}")
os.makedirs(path_new, exist_ok=True)


run_one_repetition_metrics_both(
    data,
    split_seed=10 * iteration_id,
    test_size=test_size,
    rel_sigma=rel_sigma,
    lambda_grid=lambda_grid,
)
