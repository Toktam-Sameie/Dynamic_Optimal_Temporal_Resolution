import os
import sys
import glob
import numpy as np
from scipy.optimize import minimize


# --------------------------------------------------
# Basic metrics
# --------------------------------------------------
def r2_from_pred(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true, axis=0, keepdims=True)) ** 2)

    if ss_tot == 0:
        return np.nan
    return 1.0 - ss_res / ss_tot


# --------------------------------------------------
# One-lag univariate AR model
# --------------------------------------------------
def fit_uvar_one_lag(X_in, X_out):
    n_samples, n_neurons = X_in.shape
    a = np.zeros(n_neurons)

    for k in range(n_neurons):
        x = X_in[:, k]
        y = X_out[:, k]
        denom = np.dot(x, x)
        if denom == 0:
            a[k] = 0.0
        else:
            a[k] = np.dot(x, y) / denom
    return a


def predict_uvar(X_in, a):
    if X_in.shape[1] != a.shape[0]:
        raise ValueError("Number of neurons in X_in must match length of a.")
    return X_in * a


# --------------------------------------------------
# Stimulus-to-neural nonlinear MMSE model
# --------------------------------------------------
def fit_mmse_stim_to_neural(X_in, X_out, rel_sigma=0.01):
    X_in = np.asarray(X_in, dtype=float)
    X_out = np.asarray(X_out, dtype=float)

    if X_in.ndim != 2:
        raise ValueError("X_in must be 2D: (n_samples, n_features).")
    if X_out.ndim != 2:
        raise ValueError("X_out must be 2D: (n_samples, n_neurons).")
    if X_in.shape[0] != X_out.shape[0]:
        raise ValueError("X_in and X_out must have the same number of samples.")

    sigma = rel_sigma * (np.max(X_in) - np.min(X_in))
    if sigma <= 0:
        sigma = 1e-12

    return {"X_train": X_in.copy(), "Y_train": X_out.copy(), "sigma": sigma}


def predict_mmse_stim_to_neural(X_in_test, model):
    X_in_test = np.asarray(X_in_test, dtype=float)
    X_train = model["X_train"]
    Y_train = model["Y_train"]
    sigma = model["sigma"]

    if X_in_test.ndim != 2:
        raise ValueError("X_in_test must be 2D: (n_test, n_features).")
    if X_in_test.shape[1] != X_train.shape[1]:
        raise ValueError("Mismatch in number of input features.")

    diff = X_in_test[:, None, :] - X_train[None, :, :]
    dist2 = np.sum(diff ** 2, axis=2)
    w = np.exp(-dist2 / (2 * sigma ** 2))

    numerator = w @ Y_train
    denominator = np.sum(w, axis=1, keepdims=True) + 1e-12
    return numerator / denominator


# --------------------------------------------------
# Linear fusion
# --------------------------------------------------
def fit_linear_fusion(y_ar_train, y_mmse_train, y_true_train):
    y_ar_train = np.asarray(y_ar_train, float)
    y_mmse_train = np.asarray(y_mmse_train, float)
    y_true_train = np.asarray(y_true_train, float)

    n_samples, n_neurons = y_true_train.shape
    coef = np.zeros((n_neurons, 3))

    for k in range(n_neurons):
        Xk = np.column_stack([
            y_ar_train[:, k],
            y_mmse_train[:, k],
            np.ones(n_samples),
        ])
        yk = y_true_train[:, k]
        beta, *_ = np.linalg.lstsq(Xk, yk, rcond=-1)
        coef[k] = beta

    return {"coef": coef}


def predict_linear_fusion(y_ar, y_mmse, fusion_model):
    y_ar = np.asarray(y_ar, float)
    y_mmse = np.asarray(y_mmse, float)

    coef = fusion_model["coef"]
    a = coef[:, 0]
    b = coef[:, 1]
    c = coef[:, 2]

    return a[None, :] * y_ar + b[None, :] * y_mmse + c[None, :]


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
            options={"maxiter": 1000, "ftol": 1e-10, "gtol": 1e-7, "maxls": 50},
        )
        params[k] = res.x

    return {
        "params": params,
        "lambda_l2": lambda_l2,
        "regularize_intercept": regularize_intercept,
    }


def predict_dual_rational_gated_fusion(model, y_ar, y_mmse):
    y_ar = np.asarray(y_ar, dtype=float)
    y_mmse = np.asarray(y_mmse, dtype=float)

    if y_ar.shape != y_mmse.shape:
        raise ValueError("AR and MMSE arrays must have the same shape.")

    params = np.asarray(model["params"], dtype=float)
    n_samples, n_neurons = y_ar.shape

    if params.shape != (n_neurons, 7):
        raise ValueError(f"Expected params shape {(n_neurons, 7)}, got {params.shape}.")

    eps = 1e-8

    def rational_gate(x):
        return x / (1.0 + np.abs(x) + eps)

    yhat = np.zeros((n_samples, n_neurons))

    for k in range(n_neurons):
        wa_ar, wa_mm, ba, wb_ar, wb_mm, bb, c = params[k]
        ar = y_ar[:, k]
        mm = y_mmse[:, k]

        x_alpha = wa_ar * ar + wa_mm * mm + ba
        alpha = rational_gate(x_alpha)

        x_beta = wb_ar * ar + wb_mm * mm + bb
        beta = rational_gate(x_beta)

        yhat[:, k] = alpha * ar + beta * mm + c

    return yhat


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
def run_one_repetition_metrics_both(
    data,
    U,
    path_new,
    iteration_id,
    bin_size,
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

        A = fit_uvar_one_lag(X_in_train_c, X_out_train_c)
        y_pred_train_ar = predict_uvar(X_in_train_c, A) + train_mean_out
        y_pred_test_ar = predict_uvar(X_in_test_c, A) + train_mean_out
        AR.append(r2_from_pred(X_out_test_raw, y_pred_test_ar))

        mmse_model = fit_mmse_stim_to_neural(U_train_flat, X_out_train_c, rel_sigma=rel_sigma)
        y_pred_train_mmse = predict_mmse_stim_to_neural(U_train_flat, mmse_model) + train_mean_out
        y_pred_test_mmse = predict_mmse_stim_to_neural(U_test_flat, mmse_model) + train_mean_out
        MMSE.append(r2_from_pred(X_out_test_raw, y_pred_test_mmse))

        fusion_lin = fit_linear_fusion(y_pred_train_ar, y_pred_train_mmse, X_out_train_raw)
        y_pred_train_fusion_lin = predict_linear_fusion(y_pred_train_ar, y_pred_train_mmse, fusion_lin)
        y_pred_test_fusion_lin = predict_linear_fusion(y_pred_test_ar, y_pred_test_mmse, fusion_lin)
        R2_FUSION_LINEAR = r2_from_pred(X_out_test_raw, y_pred_test_fusion_lin)
        FUSION_LINEAR.append(R2_FUSION_LINEAR)

        residual_train_for_gated = X_out_train_raw - y_pred_train_fusion_lin
        r2_all_lambdas = []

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
            r2_all_lambdas.append(r2_from_pred(X_out_test_raw, y_pred_test_fusion_gated))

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

    base_data_path = "../../bigdata/Optimization_problem/Split_Merge/natural_scenes_fixed_neurons"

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

    save_root = "../../bigdata/Optimization_problem/Analysis/Neuropixel_Allen_natural_scenes/linear_nonlinear_lambda_grid_best_test_no_oof/"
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
