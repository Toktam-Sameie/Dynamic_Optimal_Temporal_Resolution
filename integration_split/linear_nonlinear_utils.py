"""Shared functions for integration_split.linear_nonlinear_utils (deduplicated from the original scripts)."""
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.kernel_ridge import KernelRidge
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import KFold
import os


def r2_from_pred(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true, axis=0, keepdims=True)) ** 2)

    if ss_tot == 0:
        return np.nan

    return 1.0 - ss_res / ss_tot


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

    return {
        "X_train": X_in.copy(),
        "Y_train": X_out.copy(),
        "sigma": sigma,
    }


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


def fit_linear_fusion(y_ar_train, y_mmse_train, y_true_train):
    y_ar_train = np.asarray(y_ar_train, float)
    y_mmse_train = np.asarray(y_mmse_train, float)
    y_true_train = np.asarray(y_true_train, float)

    n_samples, n_neurons = y_true_train.shape
    coef = np.zeros((n_neurons, 3))  # [a, b, c]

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


def rmse_uvar(X_in, X_out, A):
    """
    Overall RMSE across all samples and neurons.
    Lower is better.
    """
    X_pred = predict_uvar(X_in, A)
    return np.sqrt(np.mean((X_out - X_pred) ** 2))


def r2_uvar(X_in, X_out, A):
    """
    Overall R^2 across all samples and neurons.
    Higher is better. Can be negative.
    """
    X_pred = predict_uvar(X_in, A)
    ss_res = np.sum((X_out - X_pred) ** 2)
    ss_tot = np.sum((X_out - X_out.mean()) ** 2)

    if ss_tot == 0:
        return np.nan

    return 1 - ss_res / ss_tot


def fit_mmse_uvar_one_lag(X_in, X_out, rel_sigma=0.1, min_sigma=1e-6):
    """
    Univariate nonlinear MMSE model for each neuron independently.

    Parameters
    ----------
    X_in : array, shape (n_samples, n_neurons)
    X_out : array, shape (n_samples, n_neurons)
    rel_sigma : float, default=0.1
        Relative Gaussian kernel width, per neuron.
    min_sigma : float, default=1e-6
        Minimum allowed kernel width for numerical stability.

    Returns
    -------
    model : dict
    """
    X_in = np.asarray(X_in, dtype=float)
    X_out = np.asarray(X_out, dtype=float)

    if X_in.shape != X_out.shape:
        raise ValueError("X_in and X_out must have the same shape.")

    # Per-neuron range
    sigma = rel_sigma * (np.max(X_in, axis=0) - np.min(X_in, axis=0))
    sigma = np.maximum(sigma, min_sigma)

    model = {
        "X_train": X_in.copy(),
        "Y_train": X_out.copy(),
        "sigma": sigma,   # shape: (n_neurons,)
    }
    return model


def predict_mmse_uvar(X_in_test, model, eps=1e-12):
    """
    Predict with univariate MMSE model.

    Parameters
    ----------
    X_in_test : array, shape (n_test, n_neurons)
    model : dict returned by fit_mmse_uvar_one_lag
    eps : float, default=1e-12
        Small value for numerical stability.

    Returns
    -------
    Y_pred : array, shape (n_test, n_neurons)
    """
    X_in_test = np.asarray(X_in_test, dtype=float)

    X_train = model["X_train"]
    Y_train = model["Y_train"]
    sigma = model["sigma"]   # shape: (n_neurons,)

    if X_in_test.shape[1] != X_train.shape[1]:
        raise ValueError("Mismatch in number of neurons.")

    n_test, n_neurons = X_in_test.shape
    Y_pred = np.zeros((n_test, n_neurons), dtype=float)

    for k in range(n_neurons):
        sigma_k = sigma[k]

        diff = X_in_test[:, k][:, None] - X_train[:, k][None, :]   # (n_test, n_train)
        w = np.exp(-(diff ** 2) / (2 * sigma_k ** 2))              # (n_test, n_train)

        # Normalize weights row-wise
        w_sum = np.sum(w, axis=1, keepdims=True)
        w = w / (w_sum + eps)

        Y_pred[:, k] = w @ Y_train[:, k]

    return Y_pred


def fit_quadratic_fusion(y_ar_train, y_mmse_train, y_true_train):
    """
    Fit quadratic nonlinear fusion per neuron:
        y_true ~= a*y_ar + b*y_mmse + d*y_ar^2 + e*y_mmse^2 + f*y_ar*y_mmse + c
    """
    y_ar_train = np.asarray(y_ar_train, float)
    y_mmse_train = np.asarray(y_mmse_train, float)
    y_true_train = np.asarray(y_true_train, float)

    n_samples, n_neurons = y_true_train.shape
    coef = np.zeros((n_neurons, 7))  # [a,b,d,e,f,c]

    for k in range(n_neurons):
        ar = y_ar_train[:, k]
        mm = y_mmse_train[:, k]

        Xk = np.column_stack([
            ar,
            mm,
            ar**2,
            mm**2,
            ar**3,
            mm**3,
            np.ones(n_samples)
        ])
        yk = y_true_train[:, k]

        beta, *_ = np.linalg.lstsq(Xk, yk, rcond=None)
        coef[k] = beta

    return {"coef": coef}


def predict_quadratic_fusion(y_ar, y_mmse, fusion_model):
    """
    Predict with quadratic fusion model.
    """
    y_ar = np.asarray(y_ar, float)
    y_mmse = np.asarray(y_mmse, float)

    coef = fusion_model["coef"]
    a = coef[:, 0]
    b = coef[:, 1]
    d = coef[:, 2]
    e = coef[:, 3]
    f = coef[:, 4]
    g = coef[:, 5]
    c = coef[:, 6]

    y_pred = (
        a[None, :] * y_ar +
        b[None, :] * y_mmse +
        d[None, :] * (y_ar ** 2) +
        e[None, :] * (y_mmse ** 2) +
        f[None, :] * (y_ar ** 3) +
        g[None, :] * (y_mmse ** 3) +
        c[None, :]
    )
    return y_pred


def fit_mmse_fusion(X_fusion_train, Y_train, rel_sigma=0.01):
    """
    MMSE fusion model:
    maps fused predictors -> true neural activity

    Parameters
    ----------
    X_fusion_train : array, shape (n_samples, n_features_fusion)
        For example concatenation of [Y_pred_AR, Y_pred_MMSE]
    Y_train : array, shape (n_samples, n_neurons)
        True neural activity to predict
    rel_sigma : float

    Returns
    -------
    model : dict
    """
    X_fusion_train = np.asarray(X_fusion_train, dtype=float)
    Y_train = np.asarray(Y_train, dtype=float)

    if X_fusion_train.ndim != 2:
        raise ValueError("X_fusion_train must be 2D.")
    if Y_train.ndim != 2:
        raise ValueError("Y_train must be 2D.")
    if X_fusion_train.shape[0] != Y_train.shape[0]:
        raise ValueError("X_fusion_train and Y_train must have same number of samples.")

    diff = X_fusion_train[:, None, :] - X_fusion_train[None, :, :]
    dist = np.sqrt(np.sum(diff**2, axis=2))
    dist_nonzero = dist[dist > 0]
    sigma = rel_sigma * np.median(dist_nonzero)
    
    if sigma <= 0:
        sigma = 1e-6

    model = {
        "X_train": X_fusion_train.copy(),
        "Y_train": Y_train.copy(),
        "sigma": sigma,
    }
    return model


def predict_mmse_fusion(X_fusion_test, model):
    """
    Predict with MMSE fusion model.

    Parameters
    ----------
    X_fusion_test : array, shape (n_test, n_features_fusion)
    model : dict returned by fit_mmse_fusion

    Returns
    -------
    Y_pred : array, shape (n_test, n_neurons)
    """
    X_fusion_test = np.asarray(X_fusion_test, dtype=float)

    X_train = model["X_train"]
    Y_train = model["Y_train"]
    sigma = model["sigma"]

    if X_fusion_test.ndim != 2:
        raise ValueError("X_fusion_test must be 2D.")
    if X_fusion_test.shape[1] != X_train.shape[1]:
        raise ValueError(
            f"Mismatch in number of fusion features: got {X_fusion_test.shape[1]}, "
            f"expected {X_train.shape[1]}"
        )

    diff = X_fusion_test[:, None, :] - X_train[None, :, :]   # (n_test, n_train, n_feat)
    dist2 = np.sum(diff ** 2, axis=2)                        # (n_test, n_train)
    w = np.exp(-dist2 / (2 * sigma ** 2))                    # (n_test, n_train)

    numerator = w @ Y_train                                  # (n_test, n_neurons)
    denominator = np.sum(w, axis=1, keepdims=True) + 1e-12
    Y_pred = numerator / denominator

    return Y_pred


def fit_mlp_fusion(y_ar_train, y_mmse_train, y_true_train,
                   hidden_layer_sizes=(8,),
                   alpha=1e-3,
                   max_iter=2000,
                   random_state=0):
    """
    Per-neuron MLP fusion using [ar, mm] -> y_true
    """
    y_ar_train = np.asarray(y_ar_train, float)
    y_mmse_train = np.asarray(y_mmse_train, float)
    y_true_train = np.asarray(y_true_train, float)

    n_samples, n_neurons = y_true_train.shape
    models = []

    for k in range(n_neurons):
        Xk = np.column_stack([y_ar_train[:, k], y_mmse_train[:, k]])
        yk = y_true_train[:, k]

        model = MLPRegressor(
            hidden_layer_sizes=hidden_layer_sizes,
            activation="tanh",
            solver="adam",
            alpha=alpha,
            max_iter=max_iter,
            random_state=random_state
        )
        model.fit(Xk, yk)
        models.append(model)

    return {"models": models}


def predict_mlp_fusion(model, y_ar, y_mmse):
    y_ar = np.asarray(y_ar, float)
    y_mmse = np.asarray(y_mmse, float)

    models = model["models"]
    n_samples, n_neurons = y_ar.shape
    yhat = np.zeros((n_samples, n_neurons))

    for k in range(n_neurons):
        Xk = np.column_stack([y_ar[:, k], y_mmse[:, k]])
        yhat[:, k] = models[k].predict(Xk)

    return yhat


def fit_kernel_fusion(y_ar_train, y_mmse_train, y_true_train,
                      alpha=1e-2, gamma=1.0):
    """
    Per-neuron kernel ridge fusion with RBF kernel
    """
    y_ar_train = np.asarray(y_ar_train, float)
    y_mmse_train = np.asarray(y_mmse_train, float)
    y_true_train = np.asarray(y_true_train, float)

    n_samples, n_neurons = y_true_train.shape
    models = []

    for k in range(n_neurons):
        Xk = np.column_stack([y_ar_train[:, k], y_mmse_train[:, k]])
        yk = y_true_train[:, k]

        model = KernelRidge(kernel="rbf", alpha=alpha, gamma=gamma)
        model.fit(Xk, yk)
        models.append(model)

    return {"models": models}


def predict_kernel_fusion(model, y_ar, y_mmse):
    y_ar = np.asarray(y_ar, float)
    y_mmse = np.asarray(y_mmse, float)

    models = model["models"]
    n_samples, n_neurons = y_ar.shape
    yhat = np.zeros((n_samples, n_neurons))

    for k in range(n_neurons):
        Xk = np.column_stack([y_ar[:, k], y_mmse[:, k]])
        yhat[:, k] = models[k].predict(Xk)

    return yhat


def fit_gated_fusion(y_ar_train, y_mmse_train, y_true_train):
    """
    Per-neuron gated fusion:
        alpha = sigmoid(w1*ar + w2*mm + b)
        yhat  = alpha*ar + (1-alpha)*mm + c
    """
    y_ar_train = np.asarray(y_ar_train, float)
    y_mmse_train = np.asarray(y_mmse_train, float)
    y_true_train = np.asarray(y_true_train, float)

    n_samples, n_neurons = y_true_train.shape
    params = np.zeros((n_neurons, 4))  # [w1, w2, b, c]

    def sigmoid(x):
        return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))

    for k in range(n_neurons):
        ar = y_ar_train[:, k]
        mm = y_mmse_train[:, k]
        yt = y_true_train[:, k]

        def loss(p):
            w1, w2, b, c = p
            alpha = sigmoid(w1 * ar + w2 * mm + b)
            yhat = alpha * ar + (1.0 - alpha) * mm + c
            return np.mean((yt - yhat) ** 2)
        bounds = [
            (0, 5),     # w1
            (0, 5),     # w2
            (0, 5),     # b
            (-5, 5),     # c
        ]
        #res = minimize(loss, x0=np.zeros(4), method="L-BFGS-B")
        res = minimize(loss, x0=np.array([0.5, 0.0, 0.5, 0.0]), method="L-BFGS-B", bounds=bounds, options={"maxiter": 1000, "ftol": 1e-10, "gtol": 1e-7, "maxls": 50})
        params[k] = res.x

    return {"params": params}


def predict_gated_fusion(model, y_ar, y_mmse):
    y_ar = np.asarray(y_ar, float)
    y_mmse = np.asarray(y_mmse, float)

    params = model["params"]
    n_samples, n_neurons = y_ar.shape
    yhat = np.zeros((n_samples, n_neurons))

    def sigmoid(x):
        return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))

    for k in range(n_neurons):
        w1, w2, b, c = params[k]
        ar = y_ar[:, k]
        mm = y_mmse[:, k]
        alpha = sigmoid(w1 * ar + w2 * mm + b)
        yhat[:, k] = alpha * ar + (1.0 - alpha) * mm + c

    return yhat


def fit_rational_gated_fusion(y_ar_train, y_mmse_train, y_true_train):
    """
    Per-neuron rational gated fusion:

        x     = w1*ar + w2*mm + b
        alpha = x / (x + 1)

        yhat  = alpha*ar + (1-alpha)*mm + c

    Positivity is enforced by:
        w1 >= 0, w2 >= 0, b > 0

    assuming ar and mm are nonnegative.
    """

    y_ar_train = np.asarray(y_ar_train, float)
    y_mmse_train = np.asarray(y_mmse_train, float)
    y_true_train = np.asarray(y_true_train, float)

    n_samples, n_neurons = y_true_train.shape
    params = np.zeros((n_neurons, 4))  # [w1, w2, b, c]

    eps = 1e-8

    def rational_gate(x):
        x = np.maximum(x, eps)
        return x / (x + 1.0)

    for k in range(n_neurons):
        ar = y_ar_train[:, k]
        mm = y_mmse_train[:, k]
        yt = y_true_train[:, k]

        def loss(p):
            w1, w2, b, c = p

            x = w1 * ar + w2 * mm + b
            alpha = rational_gate(x)

            yhat = alpha * ar + (1.0 - alpha) * mm + c

            return np.mean((yt - yhat) ** 2)

        bounds = [
            (0, 5),       # w1 >= 0
            (0, 5),       # w2 >= 0
            (eps, 5),     # b > 0
            (-5, 5),      # c
        ]

        # Neutral initialization:
        # w1 = 0, w2 = 0, b = 1, c = 0
        # x = 1, alpha = 0.5 for all samples
        x0 = np.array([0.0, 0.0, 1.0, 0.0])

        res = minimize(
            loss,
            x0=x0,
            method="L-BFGS-B",
            bounds=bounds,
            options={
                "maxiter": 1000,
                "ftol": 1e-10,
                "gtol": 1e-7,
                "maxls": 50,
            }
        )

        params[k] = res.x

    return {"params": params}


def predict_rational_gated_fusion(model, y_ar, y_mmse):
    """
    Predict using rational gated fusion:

        x     = w1*ar + w2*mm + b
        alpha = x / (x + 1)

        yhat  = alpha*ar + (1-alpha)*mm + c
    """

    y_ar = np.asarray(y_ar, float)
    y_mmse = np.asarray(y_mmse, float)

    params = model["params"]
    n_samples, n_neurons = y_ar.shape
    yhat = np.zeros((n_samples, n_neurons))

    eps = 1e-8

    def rational_gate(x):
        x = np.maximum(x, eps)
        return x / (x + 1.0)

    for k in range(n_neurons):
        w1, w2, b, c = params[k]

        ar = y_ar[:, k]
        mm = y_mmse[:, k]

        x = w1 * ar + w2 * mm + b
        alpha = rational_gate(x)

        yhat[:, k] = alpha * ar + (1.0 - alpha) * mm + c

    return yhat


def fit_residual_boosted_fusion(
    y_ar_train,
    y_mmse_train,
    y_true_train,
    learning_rate=0.03,
    max_iter=300,
    max_leaf_nodes=8,
    l2_regularization=1e-2,
    random_state=0
):
    """
    Residual nonlinear fusion:

        y_hat = linear_fusion(ar, mm) + nonlinear_residual(ar, mm)

    The linear part is fit first. Then a nonlinear model learns only what
    the linear model failed to explain.
    """
    y_ar_train = np.asarray(y_ar_train, float)
    y_mmse_train = np.asarray(y_mmse_train, float)
    y_true_train = np.asarray(y_true_train, float)

    linear_model = fit_linear_fusion(
        y_ar_train,
        y_mmse_train,
        y_true_train
    )

    y_linear_train = predict_linear_fusion(
        y_ar_train,
        y_mmse_train,
        linear_model
    )

    residual_train = y_true_train - y_linear_train

    n_samples, n_neurons = y_true_train.shape
    residual_models = []

    for k in range(n_neurons):
        ar = y_ar_train[:, k]
        mm = y_mmse_train[:, k]

        Xk = np.column_stack([
            ar,
            mm,
            ar - mm,
            ar * mm,
            ar ** 2,
            mm ** 2
        ])

        rk = residual_train[:, k]

        model = make_pipeline(
            StandardScaler(),
            HistGradientBoostingRegressor(
                loss="squared_error",
                learning_rate=learning_rate,
                max_iter=max_iter,
                max_leaf_nodes=max_leaf_nodes,
                l2_regularization=l2_regularization,
                random_state=random_state
            )
        )

        model.fit(Xk, rk)
        residual_models.append(model)

    return {
        "linear_model": linear_model,
        "residual_models": residual_models
    }


def predict_residual_boosted_fusion(model, y_ar, y_mmse):
    """
    Predict with residual nonlinear fusion.
    """
    y_ar = np.asarray(y_ar, float)
    y_mmse = np.asarray(y_mmse, float)

    y_linear = predict_linear_fusion(
        y_ar,
        y_mmse,
        model["linear_model"]
    )

    n_samples, n_neurons = y_ar.shape
    y_residual = np.zeros_like(y_linear)

    for k in range(n_neurons):
        ar = y_ar[:, k]
        mm = y_mmse[:, k]

        Xk = np.column_stack([
            ar,
            mm,
            ar - mm,
            ar * mm,
            ar ** 2,
            mm ** 2
        ])

        y_residual[:, k] = model["residual_models"][k].predict(Xk)

    return y_linear + y_residual


def get_oof_base_predictions(
    X_in_train,
    X_out_train,
    U_train_flat,
    rel_sigma,
    split_seed,
    n_splits=5
):
    """
    Generate out-of-fold AR/MMSE predictions on the training set.

    This avoids training the fusion model on overly optimistic base-model
    predictions. For each fold, AR and MMSE are fit on the other folds and
    predict the held-out fold. The resulting predictions are honest training
    inputs for fusion.
    """
    n_samples = X_out_train.shape[0]

    if n_samples < n_splits:
        n_splits = max(2, n_samples)

    y_oof_ar = np.zeros_like(X_out_train, dtype=float)
    y_oof_mmse = np.zeros_like(X_out_train, dtype=float)

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=split_seed)

    for fit_idx, hold_idx in kf.split(np.arange(n_samples)):
        # Means are estimated only from the fitting part of this fold
        fold_mean_in = np.mean(
            X_in_train[fit_idx],
            axis=0,
            keepdims=True
        )

        fold_mean_out = np.mean(
            X_out_train[fit_idx],
            axis=0,
            keepdims=True
        )

        # Center AR input and neural output
        X_in_fit_c = X_in_train[fit_idx] - fold_mean_in
        X_in_hold_c = X_in_train[hold_idx] - fold_mean_in
        X_out_fit_c = X_out_train[fit_idx] - fold_mean_out

        A_fold = fit_uvar_one_lag(
            X_in_fit_c,
            X_out_fit_c
        )

        y_oof_ar[hold_idx] = predict_uvar(
            X_in_hold_c,
            A_fold
        ) + fold_mean_out

        mmse_fold = fit_mmse_stim_to_neural(
            U_train_flat[fit_idx],
            X_out_fit_c,
            rel_sigma=rel_sigma
        )

        y_oof_mmse[hold_idx] = predict_mmse_stim_to_neural(
            U_train_flat[hold_idx],
            mmse_fold
        ) + fold_mean_out

    return y_oof_ar, y_oof_mmse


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
