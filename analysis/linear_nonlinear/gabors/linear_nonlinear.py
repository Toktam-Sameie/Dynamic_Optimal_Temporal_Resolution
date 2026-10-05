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

        #res = minimize(loss, x0=np.zeros(4), method="L-BFGS-B")
        res = minimize(loss, x0=np.array([0.0, 0.0, 0.0, 0.0]), method="L-BFGS-B", bounds=[(-5, 5), (-5, 5), (-5, 5), (-5, 5)], options={"maxiter": 1000, "ftol": 1e-10, "gtol": 1e-7, "maxls": 50})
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

    return yhat , alpha

import numpy as np
from sklearn.neural_network import MLPRegressor


import numpy as np
from sklearn.kernel_ridge import KernelRidge
import os
BIGDATA = os.environ.get("BIGDATA", os.path.expanduser("~/bigdata"))  # data root


##############################################
def run_one_repetition_metrics_both(data, split_seed, test_size=10, rel_sigma=0.01):
    """
    Final corrected version for raw data with shape:
        data: (n_classes, n_trials, n_neurons, n_time_points)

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

    val_size = 10

    if val_size + test_size >= n_trials:
        raise ValueError(
            "val_size + test_size must be smaller than number of trials per class."
        )

    if n_time_points < 2 * bin_size:
        raise ValueError(
            f"n_time_points must be at least 2*bin_size. "
            f"Got n_time_points={n_time_points}, bin_size={bin_size}."
        )

    # --------------------------------------------------
    # 1. Split train / val / test within each class
    # --------------------------------------------------
    train_size = n_trials - val_size - test_size
    rng = np.random.RandomState(split_seed)

    train = np.empty((n_classes, train_size, n_neurons, n_time_points), dtype=data.dtype)
    val   = np.empty((n_classes, val_size,   n_neurons, n_time_points), dtype=data.dtype)
    test  = np.empty((n_classes, test_size,  n_neurons, n_time_points), dtype=data.dtype)

    U_train = np.empty((n_classes, train_size, n_features), dtype=U_array.dtype)
    U_val   = np.empty((n_classes, val_size,   n_features), dtype=U_array.dtype)
    U_test  = np.empty((n_classes, test_size,  n_features), dtype=U_array.dtype)

    for cls in range(n_classes):
        perm = rng.permutation(n_trials)

        test_idx  = perm[:test_size]
        val_idx   = perm[test_size:test_size + val_size]
        train_idx = perm[test_size + val_size:]

        train[cls] = data[cls, train_idx]
        val[cls]   = data[cls, val_idx]
        test[cls]  = data[cls, test_idx]

        U_train[cls] = U_array[cls, train_idx]
        U_val[cls]   = U_array[cls, val_idx]
        U_test[cls]  = U_array[cls, test_idx]

    # --------------------------------------------------
    # 2. Flatten class and trial dimensions
    # --------------------------------------------------
    train_flat_raw = train.reshape(-1, n_neurons, n_time_points)
    val_flat_raw   = val.reshape(-1, n_neurons, n_time_points)
    test_flat_raw  = test.reshape(-1, n_neurons, n_time_points)

    U_train_flat = U_train.reshape(-1, n_features)
    U_val_flat   = U_val.reshape(-1, n_features)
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
    Linear_param , Gated_param = [] , []

    for sys_idx in range(n_systems):

        # --------------------------------------------------
        # Previous window: t : t + bin_size
        # Next window:     t + bin_size : t + 2*bin_size
        # --------------------------------------------------
        X_in_train_window = train_flat_raw[:, :, sys_idx : sys_idx + bin_size]
        X_in_val_window   = val_flat_raw[:, :, sys_idx : sys_idx + bin_size]
        X_in_test_window  = test_flat_raw[:, :, sys_idx : sys_idx + bin_size]

        X_out_train_window = train_flat_raw[:, :, sys_idx + bin_size : sys_idx + 2 * bin_size]
        X_out_val_window   = val_flat_raw[:, :, sys_idx + bin_size : sys_idx + 2 * bin_size]
        X_out_test_window  = test_flat_raw[:, :, sys_idx + bin_size : sys_idx + 2 * bin_size]

        # Sum spikes inside each window
        # Shape: (n_samples, n_neurons)
        X_in_train  = X_in_train_window.sum(axis=-1)
        X_in_val    = X_in_val_window.sum(axis=-1)
        X_in_test   = X_in_test_window.sum(axis=-1)

        X_out_train = X_out_train_window.sum(axis=-1)
        X_out_val   = X_out_val_window.sum(axis=-1)
        X_out_test  = X_out_test_window.sum(axis=-1)

        # --------------------------------------------------
        # 4. Zero-mean using training data only
        # --------------------------------------------------
        train_mean_in = np.mean(X_in_train, axis=0, keepdims=True)
        train_mean_out = np.mean(X_out_train, axis=0, keepdims=True)

        X_in_train = X_in_train - train_mean_in
        X_in_val   = X_in_val   - train_mean_in
        X_in_test  = X_in_test  - train_mean_in

        X_out_train = X_out_train - train_mean_out
        X_out_val   = X_out_val   - train_mean_out
        X_out_test  = X_out_test  - train_mean_out

        # --------------------------------------------------
        # 5. AR model: previous neural window -> next neural window
        # --------------------------------------------------
        if sys_idx == 0:
            A = fit_uvar_one_lag(X_in_train, X_out_train)

        y_pred_train_ar = predict_uvar(X_in_train, A)
        y_pred_val_ar   = predict_uvar(X_in_val, A)
        y_pred_test_ar  = predict_uvar(X_in_test, A)

        R2_AR = r2_uvar(X_in_test, X_out_test, A)
        AR.append(R2_AR)

        # --------------------------------------------------
        # 6. MMSE model: stimulus features -> next neural window
        # --------------------------------------------------
        mmse_model = fit_mmse_stim_to_neural(
            U_train_flat,
            X_out_train,
            rel_sigma=rel_sigma
        )

        y_pred_train_mmse = predict_mmse_stim_to_neural(U_train_flat, mmse_model)
        y_pred_val_mmse   = predict_mmse_stim_to_neural(U_val_flat, mmse_model)
        y_pred_test_mmse  = predict_mmse_stim_to_neural(U_test_flat, mmse_model)

        R2_MMSE = r2_from_pred(X_out_test, y_pred_test_mmse)
        MMSE.append(R2_MMSE)

        # --------------------------------------------------
        # 7. Linear fusion
        # --------------------------------------------------
        fusion_lin = fit_linear_fusion(
            y_pred_val_ar,
            y_pred_val_mmse,
            X_out_val
        )

        y_pred_test_fusion_lin = predict_linear_fusion(
            y_pred_test_ar,
            y_pred_test_mmse,
            fusion_lin
        )

        R2_FUSION_LINEAR = r2_from_pred(X_out_test, y_pred_test_fusion_lin)
        FUSION_LINEAR.append(R2_FUSION_LINEAR)
        Linear_param.append(fusion_lin)
        # --------------------------------------------------
        # 8. Gated fusion
        # --------------------------------------------------
        fusion_gated = fit_gated_fusion(
            y_pred_val_ar,
            y_pred_val_mmse,
            X_out_val
        )

        y_pred_test_fusion_gated ,alpha  = predict_gated_fusion(
            fusion_gated,
            y_pred_test_ar,
            y_pred_test_mmse
        )
        Gated_param.append(alpha)
        R2_FUSION_GATED = r2_from_pred(X_out_test, y_pred_test_fusion_gated)
        FUSION_GATED.append(R2_FUSION_GATED)

        # --------------------------------------------------
        # 9. Kernel fusion
        # --------------------------------------------------
        #fusion_kernel = fit_kernel_fusion(
        #   y_pred_val_ar,
        #    y_pred_val_mmse,
        #    X_out_val
        #)

        #y_pred_test_fusion_kernel = predict_kernel_fusion(
        #    fusion_kernel,
        #    y_pred_test_ar,
        #    y_pred_test_mmse
        #)

        #R2_FUSION_KERNEL = r2_from_pred(X_out_test, y_pred_test_fusion_kernel)
        #FUSION_KERNEL.append(R2_FUSION_KERNEL)

    # --------------------------------------------------
    # 10. Save results
    # --------------------------------------------------
    np.save(os.path.join(path_iter, "AR.npy"), np.array(AR))
    np.save(os.path.join(path_iter, "MMSE.npy"), np.array(MMSE))
    np.save(os.path.join(path_iter, "FUSION_LINEAR.npy"), np.array(FUSION_LINEAR))
    np.save(os.path.join(path_iter, "FUSION_GATED.npy"), np.array(FUSION_GATED))
    #np.save(os.path.join(path_iter, "FUSION_KERNEL.npy"), np.array(FUSION_KERNEL))
    np.save(os.path.join(path_iter, "Linear_param.npy"), np.array(Linear_param, dtype=object), allow_pickle=True)
    np.save(os.path.join(path_iter, "Gated_param.npy"), np.array(Gated_param, dtype=object), allow_pickle=True)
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
iteration_id = int(sys.argv[4])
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

data = data[:,:,:,249-50:249+300]
###########################################################################
n_classes, n_trials,  n_neurons , n_time_points = data.shape
n_systems = n_time_points - 2 * bin_size + 1
number_of_dynamical_models = n_time_points - 2 * bin_size + 1

Path = BIGDATA + '/Optimization_problem/Analysis/Neuropixel_Allen/linear_nonlinear_fusion_params_linear_on_first_system/'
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
    

                            
