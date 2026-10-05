import os
import time
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from numpy import linalg as LA
from allensdk.brain_observatory.ecephys.ecephys_project_api.utilities import build_and_execute
from allensdk.brain_observatory.ecephys.ecephys_project_api.rma_engine import RmaEngine
from allensdk.brain_observatory.ecephys.ecephys_project_cache import EcephysProjectCache
from allensdk.brain_observatory.ecephys.stimulus_analysis.receptive_field_mapping import ReceptiveFieldMapping
import math
from sklearn.neighbors import KernelDensity
from tqdm.auto import tqdm
import ast
import time
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.cluster import SpectralClustering
from sklearn.cluster import AgglomerativeClustering
from multiprocessing import Pool
from sklearn.neighbors import KernelDensity
from sklearn.metrics import confusion_matrix
from sklearn.metrics import precision_recall_fscore_support
from sklearn.ensemble import RandomForestClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import KFold
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import make_pipeline
import copy
from scipy.stats import pearsonr
from scipy.stats import ttest_ind
import multiprocessing
import pickle
import argparse
import os
from sklearn.model_selection import train_test_split
import sys
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../..')))
from integration_split.linear_nonlinear_utils import (
    fit_uvar_one_lag,
    predict_uvar,
    rmse_uvar,
    r2_uvar,
    fit_mmse_uvar_one_lag,
    predict_mmse_uvar,
    fit_quadratic_fusion,
    predict_quadratic_fusion,
    fit_mmse_fusion,
    predict_mmse_fusion,
    fit_gated_fusion,
    predict_gated_fusion,
    fit_rational_gated_fusion,
    predict_rational_gated_fusion,
    fit_mlp_fusion,
    predict_mlp_fusion,
    fit_kernel_fusion,
    predict_kernel_fusion,
)


# ---------- 5) fit one-lag multivariate AR ----------


import numpy as np

# ---------- metrics ----------


# ---------- metrics ----------


def rmse_from_pred(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return np.sqrt(np.mean((y_true - y_pred) ** 2))


def r2_from_pred(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true, axis=0, keepdims=True)) ** 2)

    if ss_tot == 0:
        return np.nan

    return 1.0 - ss_res / ss_tot


def rmse_mmse_uvar(X_in_test, X_out_test, model):
    y_pred = predict_mmse_uvar(X_in_test, model)
    return rmse_from_pred(X_out_test, y_pred)


def r2_mmse_uvar(X_in_test, X_out_test, model):
    y_pred = predict_mmse_uvar(X_in_test, model)
    return r2_from_pred(X_out_test, y_pred)


import numpy as np


import numpy as np


def fit_mmse_stim_to_neural(X_in, X_out, rel_sigma=0.01):
    """
    Nonlinear MMSE model from stimulus features to neural activity.

    Parameters
    ----------
    X_in : array, shape (n_samples, n_features)
        Input stimulus features. For example:
        [x_position, y_position, orientation]
    X_out : array, shape (n_samples, n_neurons)
        Output neural activity.
    rel_sigma : float
        Relative Gaussian kernel width.

    Returns
    -------
    model : dict
        Dictionary containing training data and kernel width.
    """
    X_in = np.asarray(X_in, dtype=float)
    X_out = np.asarray(X_out, dtype=float)

    if X_in.ndim != 2:
        raise ValueError("X_in must be a 2D array of shape (n_samples, n_features).")
    if X_out.ndim != 2:
        raise ValueError("X_out must be a 2D array of shape (n_samples, n_neurons).")

    if X_in.shape[0] != X_out.shape[0]:
        raise ValueError(
            "X_in and X_out must have the same number of samples "
            f"(got {X_in.shape[0]} and {X_out.shape[0]})."
        )

    # Kernel width based on the spread of the input feature space
    sigma = rel_sigma * (np.max(X_in) - np.min(X_in))
    if sigma <= 0:
        sigma = 1e-12

    model = {
        "X_train": X_in.copy(),     # shape: (n_samples, n_features)
        "Y_train": X_out.copy(),    # shape: (n_samples, n_neurons)
        "sigma": sigma,
        "n_features": X_in.shape[1],
        "n_neurons": X_out.shape[1],
    }

    return model

import numpy as np

def predict_mmse_stim_to_neural(X_in_test, model):
    """
    Predict neural activity from multivariate stimulus features
    using a nonlinear MMSE model.

    Parameters
    ----------
    X_in_test : array, shape (n_test, n_features)
        Test input features, e.g. [x_position, y_position, orientation].
    model : dict
        Returned by fit_mmse_uvar_one_lag.

    Returns
    -------
    Y_pred : array, shape (n_test, n_neurons)
        Predicted neural activity.
    """
    X_in_test = np.asarray(X_in_test, dtype=float)

    X_train = model["X_train"]   # shape: (n_train, n_features)
    Y_train = model["Y_train"]   # shape: (n_train, n_neurons)
    sigma = model["sigma"]

    if X_in_test.ndim != 2:
        raise ValueError("X_in_test must be 2D: (n_test, n_features)")

    if X_in_test.shape[1] != X_train.shape[1]:
        raise ValueError(
            f"Mismatch in number of input features: "
            f"got {X_in_test.shape[1]}, expected {X_train.shape[1]}."
        )

    n_test = X_in_test.shape[0]
    n_neurons = Y_train.shape[1]
#     print(f"n_test: {n_test}, n_neurons: {n_neurons}")

    # Pairwise squared Euclidean distances:
    # shape -> (n_test, n_train)
    diff = X_in_test[:, None, :] - X_train[None, :, :]
    dist2 = np.sum(diff ** 2, axis=2)

    # Gaussian kernel weights
    w = np.exp(-dist2 / (2 * sigma ** 2))   # shape: (n_test, n_train)

    # Weighted average of training outputs
    numerator = w @ Y_train                  # shape: (n_test, n_neurons)
    denominator = np.sum(w, axis=1, keepdims=True) + 1e-12
    Y_pred = numerator / denominator         # shape: (n_test, n_neurons)

    return Y_pred


def rmse_from_pred(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return np.sqrt(np.mean((y_true - y_pred) ** 2))


def r2_from_pred(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true, axis=0, keepdims=True)) ** 2)

    if ss_tot == 0:
        return np.nan

    return 1.0 - ss_res / ss_tot


def rmse_mmse_uvar(X_in_test, X_out_test, model):
    y_pred = predict_mmse_uvar(X_in_test, model)
    return rmse_from_pred(X_out_test, y_pred)


def r2_mmse_uvar(X_in_test, X_out_test, model):
    y_pred = predict_mmse_uvar(X_in_test, model)
    return r2_from_pred(X_out_test, y_pred)


import numpy as np

def fit_linear_fusion(y_ar_train, y_mmse_train, y_true_train):
    """
    Fit linear fusion per neuron:
        y_true ~= a * y_ar + b * y_mmse + c

    Parameters
    ----------
    y_ar_train : array, shape (n_samples, n_neurons)
    y_mmse_train : array, shape (n_samples, n_neurons)
    y_true_train : array, shape (n_samples, n_neurons)

    Returns
    -------
    fusion_model : dict
    """
    y_ar_train = np.asarray(y_ar_train, float)
    y_mmse_train = np.asarray(y_mmse_train, float)
    y_true_train = np.asarray(y_true_train, float)

    n_samples, n_neurons = y_true_train.shape

    coef = np.zeros((n_neurons, 3))  # [a, b, c] for each neuron

    for k in range(n_neurons):
        Xk = np.column_stack([
            y_ar_train[:, k],
            y_mmse_train[:, k],
            np.ones(n_samples)
        ])
        yk = y_true_train[:, k]

        beta, *_ = np.linalg.lstsq(Xk, yk, rcond=-1)
        coef[k] = beta

    return {"coef": coef}


def predict_linear_fusion(y_ar, y_mmse, fusion_model):
    """
    Predict with linear fusion model.

    Parameters
    ----------
    y_ar : array, shape (n_samples, n_neurons)
    y_mmse : array, shape (n_samples, n_neurons)
    fusion_model : dict returned by fit_linear_fusion

    Returns
    -------
    y_pred : array, shape (n_samples, n_neurons)
    """
    y_ar = np.asarray(y_ar, float)
    y_mmse = np.asarray(y_mmse, float)

    coef = fusion_model["coef"]
    a = coef[:, 0]
    b = coef[:, 1]
    c = coef[:, 2]

    y_pred = a[None, :] * y_ar + b[None, :] * y_mmse + c[None, :]
    return y_pred


import numpy as np


import numpy as np
from scipy.optimize import minimize


import numpy as np
from sklearn.neural_network import MLPRegressor

import numpy as np
from scipy.optimize import minimize


import numpy as np
from scipy.optimize import minimize


def fit_dual_rational_gated_fusion(
    y_ar_train,
    y_mmse_train,
    y_true_train,
    lambda_l2=1e-3,
    regularize_intercept=True
):
    """
    Per-neuron fusion with two independently optimized rational gates.

        x_alpha = wa_ar*ar + wa_mm*mm + ba
        alpha   = 2*x_alpha / (x_alpha + 1)

        x_beta  = wb_ar*ar + wb_mm*mm + bb
        beta    = 2*x_beta / (x_beta + 1)

        yhat = alpha*ar + beta*mm + c

    This function can also be used as a residual corrector: pass the original
    AR/MMSE predictions as inputs and pass the residual as y_true_train.
    The softplus transform keeps the gate input positive even if values are
    negative.

    The objective is:

        mean squared error + lambda_l2 * sum(params**2)

    If regularize_intercept=False, the output intercept c is excluded from
    the L2 penalty. By default, all seven parameters are regularized.

    Parameter order:
        [wa_ar, wa_mm, ba, wb_ar, wb_mm, bb, c]
    """

    y_ar_train = np.asarray(y_ar_train, dtype=float)
    y_mmse_train = np.asarray(y_mmse_train, dtype=float)
    y_true_train = np.asarray(y_true_train, dtype=float)

    if not (
        y_ar_train.shape
        == y_mmse_train.shape
        == y_true_train.shape
    ):
        raise ValueError(
            "AR, MMSE, and true arrays must have the same shape."
        )

    _, n_neurons = y_true_train.shape

    # Seven parameters per neuron:
    # [wa_ar, wa_mm, ba, wb_ar, wb_mm, bb, c]
    params = np.zeros((n_neurons, 7))

    eps = 1e-8

    def rational_gate(x):
        # softplus keeps x positive, which makes the rational gate stable
        # for residual/centered signals that can be negative.
        #x = np.logaddexp(0.0, x) + eps
        x = np.maximum(x, 0.0)
        return x / (x + 1.0)

    def l2_penalty(p):
        if regularize_intercept:
            return np.sum(p ** 2)
        return np.sum(p[:-1] ** 2)

    bounds = [
        (0.0, 5.0),     # wa_ar
        (0.0, 5.0),     # wa_mm
        (0.0, 5.0),     # ba

        (0.0, 5.0),     # wb_ar
        (0.0, 5.0),     # wb_mm
        (0.0, 5.0),     # bb

        (-5.0, 5.0),    # c
    ]

    # Initially x_alpha = x_beta = 1, approximately neutral gates.
    x0 = np.array([
        0.0, 0.0, 0.0,   # alpha gate
        0.0, 0.0, 0.0,   # beta gate
        0.0              # output bias c
    ])

    for k in range(n_neurons):
        ar = y_ar_train[:, k]
        mm = y_mmse_train[:, k]
        yt = y_true_train[:, k]

        def loss(p):
            (
                wa_ar, wa_mm, ba,
                wb_ar, wb_mm, bb,
                c
            ) = p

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


def predict_dual_rational_gated_fusion(
    model,
    y_ar,
    y_mmse
):
    """
    Prediction with two independently optimized rational gates:

        yhat = alpha*ar + beta*mm + c
    """

    y_ar = np.asarray(y_ar, dtype=float)
    y_mmse = np.asarray(y_mmse, dtype=float)

    if y_ar.shape != y_mmse.shape:
        raise ValueError(
            "AR and MMSE arrays must have the same shape."
        )

    params = np.asarray(model["params"], dtype=float)

    n_samples, n_neurons = y_ar.shape

    if params.shape != (n_neurons, 7):
        raise ValueError(
            f"Expected params shape {(n_neurons, 7)}, "
            f"but received {params.shape}."
        )

    yhat = np.zeros((n_samples, n_neurons))
    eps = 1e-8

    def rational_gate(x):
        
        #x = np.logaddexp(0.0, x) + eps
        x = np.maximum(x, 0.0)
        return x / (x + 1.0)

    for k in range(n_neurons):
        (
            wa_ar, wa_mm, ba,
            wb_ar, wb_mm, bb,
            c
        ) = params[k]

        ar = y_ar[:, k]
        mm = y_mmse[:, k]

        x_alpha = wa_ar * ar + wa_mm * mm + ba
        alpha = rational_gate(x_alpha)

        x_beta = wb_ar * ar + wb_mm * mm + bb
        beta = rational_gate(x_beta)

        yhat[:, k] = alpha * ar + beta * mm + c

    return yhat


import numpy as np
from sklearn.kernel_ridge import KernelRidge
import os
BIGDATA = os.environ.get("BIGDATA", os.path.expanduser("~/bigdata"))  # data root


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

##############################################
def run_one_repetition_metrics_both(data, split_seed, test_size=10, rel_sigma=0.01):
    """
    Corrected version for raw data with shape:
        data: (n_classes, n_trials, n_neurons, n_time_points)

    Main correction:
        - Use train/test only at the trial level.
        - Keep test completely untouched.
        - Train fusion on out-of-fold predictions from the training set.

    For each dynamical system:
        X_in(t)  = data[:, :, :, t : t + bin_size]
        X_out(t) = data[:, :, :, t + bin_size : t + 2*bin_size]

    The two windows are non-overlapping.
    The whole pair slides by 1 ms for the next system.
    """

    path_iter = os.path.join(path_new, str(iteration_id))
    os.makedirs(path_iter, exist_ok=True)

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
        raise ValueError(
            "test_size must be smaller than number of trials per class."
        )

    if n_time_points < 2 * bin_size:
        raise ValueError(
            f"n_time_points must be at least 2*bin_size. "
            f"Got n_time_points={n_time_points}, bin_size={bin_size}."
        )

    # --------------------------------------------------
    # 1. Split train / test within each class
    # --------------------------------------------------
    # We removed the separate validation set because it made fusion train on
    # only 10 trials per class. Instead, fusion is trained on out-of-fold
    # predictions inside the training set, which avoids leakage while using
    # more data.
    train_size = n_trials - test_size
    rng = np.random.RandomState(split_seed)

    train = np.empty((n_classes, train_size, n_neurons, n_time_points), dtype=data.dtype)
    test  = np.empty((n_classes, test_size,  n_neurons, n_time_points), dtype=data.dtype)

    U_train = np.empty((n_classes, train_size, n_features), dtype=U_array.dtype)
    U_test  = np.empty((n_classes, test_size,  n_features), dtype=U_array.dtype)

    for cls in range(n_classes):
        perm = rng.permutation(n_trials)

        test_idx  = perm[:test_size]
        train_idx = perm[test_size:]

        train[cls] = data[cls, train_idx]
        test[cls]  = data[cls, test_idx]

        U_train[cls] = U_array[cls, train_idx]
        U_test[cls]  = U_array[cls, test_idx]

    # --------------------------------------------------
    # 2. Flatten class and trial dimensions
    # --------------------------------------------------
    train_flat_raw = train.reshape(-1, n_neurons, n_time_points)
    test_flat_raw  = test.reshape(-1, n_neurons, n_time_points)

    U_train_flat = U_train.reshape(-1, n_features)
    U_test_flat  = U_test.reshape(-1, n_features)

    # --------------------------------------------------
    # 3. Loop over sliding non-overlapping systems
    # --------------------------------------------------
    n_systems = n_time_points - 2 * bin_size + 1

    AR = []
    MMSE = []
    FUSION_LINEAR = []
    FUSION_GATED = []
    FUSION_KERNEL = []
    FUSION_RESIDUAL_BOOSTED = []

    for sys_idx in range(n_systems):

        # --------------------------------------------------
        # Previous window: t : t + bin_size
        # Next window:     t + bin_size : t + 2*bin_size
        # --------------------------------------------------
        X_in_train_window = train_flat_raw[:, :, sys_idx : sys_idx + bin_size]
        X_in_test_window  = test_flat_raw[:, :, sys_idx : sys_idx + bin_size]

        X_out_train_window = train_flat_raw[:, :, sys_idx + bin_size : sys_idx + 2 * bin_size]
        X_out_test_window  = test_flat_raw[:, :, sys_idx + bin_size : sys_idx + 2 * bin_size]

        # Sum spikes inside each window
        # Shape: (n_samples, n_neurons)
        X_in_train = X_in_train_window.sum(axis=-1)
        X_in_test  = X_in_test_window.sum(axis=-1)

        X_out_train = X_out_train_window.sum(axis=-1)
        X_out_test  = X_out_test_window.sum(axis=-1)

        # --------------------------------------------------
        # 4. Zero-mean using training data only
        # --------------------------------------------------
        train_mean_in = np.mean(X_in_train, axis=0, keepdims=True)
        train_mean_out = np.mean(X_out_train, axis=0, keepdims=True)

        #X_in_train = X_in_train - train_mean_in
        #X_in_test  = X_in_test  - train_mean_in

        #X_out_train = X_out_train - train_mean_out
        #X_out_test  = X_out_test  - train_mean_out

        X_in_train_raw = X_in_train.copy()
        X_in_test_raw = X_in_test.copy()

        X_out_train_raw = X_out_train.copy()
        X_out_test_raw = X_out_test.copy()

        # --------------------------------------------------
        # 5. Out-of-fold base predictions for fusion training
        # --------------------------------------------------


        #y_oof_train_ar, y_oof_train_mmse = get_oof_base_predictions(
        #    X_in_train=X_in_train_raw,
        #    X_out_train=X_out_train_raw,
        #    U_train_flat=U_train_flat,
        #    rel_sigma=rel_sigma,
        #    split_seed=split_seed + sys_idx,
        #    n_splits=5
        #)


        train_mean_in = np.mean(
            X_in_train_raw,
            axis=0,
            keepdims=True
        )

        train_mean_out = np.mean(
            X_out_train_raw,
            axis=0,
            keepdims=True
        )

        X_in_train_c = X_in_train_raw - train_mean_in
        X_in_test_c = X_in_test_raw - train_mean_in

        X_out_train_c = X_out_train_raw - train_mean_out
        X_out_test_c = X_out_test_raw - train_mean_out

        # --------------------------------------------------
        # 6. Final AR model: train on full train, evaluate on test
        # --------------------------------------------------
        A = fit_uvar_one_lag(X_in_train_c, X_out_train_c)
        y_pred_test_ar = predict_uvar(X_in_test_c, A) + train_mean_out

        R2_AR = r2_from_pred(
            X_out_test_raw,
            y_pred_test_ar
        )
        AR.append(R2_AR)

        # --------------------------------------------------
        # 7. Final MMSE model: train on full train, evaluate on test
        # --------------------------------------------------
        mmse_model = fit_mmse_stim_to_neural(
            U_train_flat,
            X_out_train_c,
            rel_sigma=rel_sigma
        )

        y_pred_test_mmse = (
            predict_mmse_stim_to_neural(U_test_flat, mmse_model)
            + train_mean_out
        )

        R2_MMSE = r2_from_pred(X_out_test_raw, y_pred_test_mmse)
        MMSE.append(R2_MMSE)

        # --------------------------------------------------
        # 8. Linear fusion
        # --------------------------------------------------
        # Fusion is trained on out-of-fold predictions from training data.
        # This is more data than the old validation set, but avoids training
        # fusion on over-optimistic base-model predictions.

        #fusion_lin = fit_linear_fusion(
        #    y_oof_train_ar,
        #    y_oof_train_mmse,
        #    X_out_train
        #)
        y_pred_train_ar = predict_uvar(X_in_train_c, A) + train_mean_out

        y_pred_train_mmse = predict_mmse_stim_to_neural(U_train_flat, mmse_model) + train_mean_out

        fusion_lin = fit_linear_fusion(
            y_pred_train_ar,
            y_pred_train_mmse,
            X_out_train
        )


        y_pred_test_fusion_lin = predict_linear_fusion(
            y_pred_test_ar,
            y_pred_test_mmse,
            fusion_lin
        )

        R2_FUSION_LINEAR = r2_from_pred(X_out_test, y_pred_test_fusion_lin)
        FUSION_LINEAR.append(R2_FUSION_LINEAR)

        # --------------------------------------------------
        # 9. Residual dual-gated fusion on top of linear fusion
        # --------------------------------------------------
        # The gated model receives exactly the same inputs as the linear
        # fusion model: OOF AR and OOF MMSE predictions.
        # Its target is ONLY the residual left by the fitted linear fusion:
        #     residual = true_output - linear_fusion_output
        # At test time:
        #     final_prediction = linear_fusion_prediction + gated_residual_prediction


        y_pred_train_fusion_lin = predict_linear_fusion(
            y_pred_train_ar,
            y_pred_train_mmse,
            fusion_lin
        )

        residual_train_for_gated = X_out_train - y_pred_train_fusion_lin

        fusion_gated = fit_dual_rational_gated_fusion(
            y_pred_train_ar,
            y_pred_train_mmse,
            residual_train_for_gated,
            lambda_l2=fusion_lambda_l2,
            regularize_intercept=True
        )

        y_pred_test_gated_residual = predict_dual_rational_gated_fusion(
            fusion_gated,
            y_pred_test_ar,
            y_pred_test_mmse
        )

        y_pred_test_fusion_gated = (
            y_pred_test_fusion_lin + y_pred_test_gated_residual
        )

        R2_FUSION_GATED = r2_from_pred(X_out_test, y_pred_test_fusion_gated)
        FUSION_GATED.append(R2_FUSION_GATED)

        # --------------------------------------------------
        # 10. Kernel fusion
        # --------------------------------------------------
        #fusion_kernel = fit_kernel_fusion(
        #    y_oof_train_ar,
        #    y_oof_train_mmse,
        #    X_out_train
        #)

        #y_pred_test_fusion_kernel = predict_kernel_fusion(
        #    fusion_kernel,
        #    y_pred_test_ar,
        #    y_pred_test_mmse
        #)

        #R2_FUSION_KERNEL = r2_from_pred(X_out_test, y_pred_test_fusion_kernel)
        #FUSION_KERNEL.append(R2_FUSION_KERNEL)

        # --------------------------------------------------
        # 11. Residual boosted nonlinear fusion
        # --------------------------------------------------
        #fusion_residual_boosted = fit_residual_boosted_fusion(
        #    y_oof_train_ar,
        #    y_oof_train_mmse,
        #    X_out_train,
        #    learning_rate=0.03,
        #    max_iter=300,
        #    max_leaf_nodes=8,
        #    l2_regularization=1e-2,
        #    random_state=split_seed + sys_idx
        #)

        #y_pred_test_residual_boosted = predict_residual_boosted_fusion(
        #    fusion_residual_boosted,
        #    y_pred_test_ar,
        #    y_pred_test_mmse
        #)

        #R2_FUSION_RESIDUAL_BOOSTED = r2_from_pred(
        #    X_out_test,
        #    y_pred_test_residual_boosted
        #)
        #FUSION_RESIDUAL_BOOSTED.append(R2_FUSION_RESIDUAL_BOOSTED)

    # --------------------------------------------------
    # 12. Save results
    # --------------------------------------------------
    np.save(os.path.join(path_iter, "AR.npy"), np.array(AR))
    np.save(os.path.join(path_iter, "MMSE.npy"), np.array(MMSE))
    np.save(os.path.join(path_iter, "FUSION_LINEAR.npy"), np.array(FUSION_LINEAR))
    np.save(os.path.join(path_iter, "FUSION_GATED.npy"), np.array(FUSION_GATED))
    #np.save(os.path.join(path_iter, "FUSION_KERNEL.npy"), np.array(FUSION_KERNEL))
    #np.save(os.path.join(path_iter, "FUSION_RESIDUAL_BOOSTED.npy"), np.array(FUSION_RESIDUAL_BOOSTED))

    return


n_repeats = 50
test_size = 10
rel_sigma = 0.01

#########################################################################

print("Arguments passed to the script:", sys.argv)

# Get the job array index
session_id = int(sys.argv[1])
br = sys.argv[2]
# directory_name = sys.argv[3]
bin_size = int(sys.argv[3])
fusion_lambda_l2 = float(sys.argv[4])
iteration_id = int(sys.argv[5])
#bin_size = int(sys.argv[4])
#########################################################################

# parts = directory_name.split("_")
# start_point = (int(parts[0]),int(parts[1])

#bin_size = 2
rel_sigma = 0.1

# ---------- 1) load data ----------
Path = BIGDATA + '/Optimization_problem/Split_Merge/'
Path = os.path.join(Path, 'Q_Q_thr')
os.makedirs(Path, exist_ok=True)

Path = os.path.join(Path, 'Gabors')
os.makedirs(Path, exist_ok=True)


    
Path_session = os.path.join(Path,str(session_id))
os.makedirs(Path_session, exist_ok=True)

path_br = os.path.join(Path_session, br)
os.makedirs(path_br, exist_ok=True)

# data = np.load(path_class + "data_25.npy")   # shape: (n_classes, n_trials, 6, n_neurons)

path_class = os.path.join(path_br, f'linear_nonlinear_sweeping_window')
os.makedirs(path_class, exist_ok=True)
# data = np.load(os.path.join(path_class , f'data_{bin_size}.npy'),allow_pickle=True)   # shape: (n_classes, n_trials, 6, n_neurons)
U = np.load(os.path.join(path_class , f'U_{bin_size}.npy'),allow_pickle=True) 
##########################################################################
Path = BIGDATA + '/Optimization_problem/Split_Merge/Gabors/'  # Define your base path

Path = os.path.join(Path,str(session_id))
os.makedirs(Path, exist_ok=True)

path_br = os.path.join(Path, br)
os.makedirs(path_br, exist_ok=True)
data = []
for ii in range(3):
    for jj in range(3):
        path_Initial_Data = os.path.join(path_br, f'Initial_Data_{ii}_{jj}_order_classes')
        os.makedirs(path_Initial_Data, exist_ok=True)
        
        
        data_path = os.path.join(path_Initial_Data, "Data.npz")
        
        
        loaded = np.load(data_path)
        
        data_loaded = loaded['data']
        data.extend(data_loaded)
data = np.array(data)

data = data[:,:,:,249-50:249+250]
###########################################################################
n_classes, n_trials,  n_neurons , n_time_points = data.shape
n_systems = n_time_points - 2 * bin_size + 1
number_of_dynamical_models = n_time_points - 2 * bin_size + 1

Path = BIGDATA + f'/Optimization_problem/Analysis/Neuropixel_Allen/linear_nonlinear_alpha_beta_dual_rational_gated_fusion_edited_mean_centring_and_gate_function_on_residual_with_regularization_{fusion_lambda_l2}_no_k_fold_no_bound/'
Path = os.path.join(Path,str(session_id))
os.makedirs(Path, exist_ok=True)

path_br = os.path.join(Path, br)
os.makedirs(path_br, exist_ok=True)

path_new = os.path.join(path_br, f'bin_{bin_size}')
os.makedirs(path_new, exist_ok=True)


run_one_repetition_metrics_both(
    data,
    split_seed=10*iteration_id ,
    test_size=test_size,
    rel_sigma=rel_sigma
)
    

                            


