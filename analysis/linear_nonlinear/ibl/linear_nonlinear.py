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
    predict_gated_fusion,
    fit_mlp_fusion,
    predict_mlp_fusion,
    fit_kernel_fusion,
    predict_kernel_fusion,
)

# ---------- 2) split train/test within each class ----------
def split_train_test_uvar(data, random_seed=0, test_size=10):
    """
    data shape: (n_classes, n_trials, 6, n_neurons)

    Returns
    -------
    train : (n_classes, n_train_trials, 6, n_neurons)
    test  : (n_classes, test_size,     6, n_neurons)
    """
    n_classes, n_trials, n_intervals, n_neurons = data.shape

    if test_size >= n_trials:
        raise ValueError("test_size must be smaller than number of trials per class.")

    train_size = n_trials - test_size
    rng = np.random.RandomState(random_seed)

    train = np.empty((n_classes, train_size, n_intervals, n_neurons), dtype=data.dtype)
    test  = np.empty((n_classes, test_size,  n_intervals, n_neurons), dtype=data.dtype)

    for cls in range(n_classes):
        perm = rng.permutation(n_trials)
        test_idx = perm[:test_size]
        train_idx = perm[test_size:]

        train[cls] = data[cls, train_idx]
        test[cls]  = data[cls, test_idx]

    return train, test


# ---------- 3) flatten classes and trials ----------
def flatten_class_trial(x):
    """
    (n_classes, n_trials, 6, n_neurons) -> (n_classes*n_trials, 6, n_neurons)
    """
    return x.reshape(-1, x.shape[2], x.shape[3])

# ---------- 4) build the 5 dynamical systems ----------
def build_uvar_systems(data_flat):
    """
    data_flat shape: (n_samples, 6, n_neurons)

    Returns list of 5 tuples:
        (X_in, X_out), each shape (n_samples, n_neurons)
    """
    systems = []
    for k in range(number_of_dynamical_models):
        X_in = data_flat[:, k, :]
        X_out = data_flat[:, k + 1, :]
        systems.append((X_in, X_out))
    return systems


# ---------- 5) fit one-lag multivariate AR ----------


import numpy as np

# ---------- metrics ----------


# ---------- metrics ----------


# ---------- one repetition ----------
def run_one_repetition_metrics(data, split_seed, test_size=10):
    train, test = split_train_test_uvar(data, random_seed=split_seed, test_size=test_size)

    train_flat = flatten_class_trial(train)
    test_flat = flatten_class_trial(test)

    train_systems = build_uvar_systems(train_flat)
    test_systems = build_uvar_systems(test_flat)

    rmse_vals = np.empty(5, dtype=float)
#     ev_vals   = np.empty(5, dtype=float)
#     corr_vals = np.empty(5, dtype=float)
    r2_vals   = np.empty(5, dtype=float)

    for sys_idx, ((X_in_train, X_out_train), (X_in_test, X_out_test)) in enumerate(
        zip(train_systems, test_systems)
    ):
        A = fit_uvar_one_lag(X_in_train, X_out_train)

        rmse_vals[sys_idx] = rmse_uvar(X_in_test, X_out_test, A)
#         ev_vals[sys_idx]   = explained_variance_mvar(X_in_test, X_out_test, A)
#         corr_vals[sys_idx] = mean_corr_mvar(X_in_test, X_out_test, A)
        r2_vals[sys_idx]   = r2_uvar(X_in_test, X_out_test, A)
    # ev_vals, corr_vals,
    return rmse_vals,  r2_vals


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


####################################################
def preparing_raw_data_extended_version(pos):
    K_test = 10
    K_train = 35

    list_of_stim_same_pos = list(grouped_by_Position.get_group(pos))
    if pos == stim1:
        list_of_stim_same_pos.remove(1)
        list_of_stim_same_pos.append(list_of_stim_same_pos[0])


    data = []
    
    for stim in list_of_stim_same_pos:
        data_interval = []
        # Now I should assign 1 to units which in a specific time bin have spiked 

        number_of_bins = int(50/interval)
        for i in range(number_of_bins)[::-1]:
            info_unit_spike_previous = spikes[spikes['stimulus_presentation_id']==stim-1]
            spikes_table_previous = spikes_bins_table(info_unit_spike_previous,time_bins[-interval*(i+1):-interval*i],unit_IDs)
            data_interval.append(spikes_table_previous.values.sum(axis=1).tolist())
            
        number_of_bins = int(250/interval)
        for i in range(number_of_bins):
            info_unit_spike = spikes[spikes['stimulus_presentation_id']==stim]
            spikes_table = spikes_bins_table(info_unit_spike,time_bins[interval*i :interval*(i+1)],unit_IDs)
            data_interval.append(spikes_table.values.sum(axis=1).tolist())

        data.append(data_interval)

    
    data = np.array(data)
  

    return data


import numpy as np

# ---------- split train/val/test within each class ----------
def split_train_val_test_uvar_linear_nonlinear(
    data,
    U_in,
    random_seed=0,
    val_size=10,
    test_size=10
):


    data = np.asarray(data)
    U_in = np.asarray(U_in)

    n_classes, n_trials, n_intervals, n_neurons = data.shape
    n_features = U_in.shape[-1]

    if U_in.shape[:2] != (n_classes, n_trials):
        raise ValueError("U_in must have shape (n_classes, n_trials, n_features).")

    if val_size < 0 or test_size < 0:
        raise ValueError("val_size and test_size must be non-negative.")

    if val_size + test_size >= n_trials:
        raise ValueError(
            "val_size + test_size must be smaller than number of trials per class."
        )

    train_size = n_trials - val_size - test_size
    rng = np.random.RandomState(random_seed)

    train   = np.empty((n_classes, train_size, n_intervals, n_neurons), dtype=data.dtype)
    val     = np.empty((n_classes, val_size,   n_intervals, n_neurons), dtype=data.dtype)
    test    = np.empty((n_classes, test_size,  n_intervals, n_neurons), dtype=data.dtype)

    U_train = np.empty((n_classes, train_size, n_features), dtype=U_in.dtype)
    U_val   = np.empty((n_classes, val_size,   n_features), dtype=U_in.dtype)
    U_test  = np.empty((n_classes, test_size,  n_features), dtype=U_in.dtype)

    for cls in range(n_classes):
        perm = rng.permutation(n_trials)

        test_idx  = perm[:test_size]
        val_idx   = perm[test_size:test_size + val_size]
        train_idx = perm[test_size + val_size:]

        train[cls]   = data[cls, train_idx]
        val[cls]     = data[cls, val_idx]
        test[cls]    = data[cls, test_idx]

        U_train[cls] = U_in[cls, train_idx]
        U_val[cls]   = U_in[cls, val_idx]
        U_test[cls]  = U_in[cls, test_idx]

    return train, val, test, U_train, U_val, U_test

def build_uvar_systems_linear_nonlinear(data_flat):
    """
    data_flat shape: (n_samples, 6, n_neurons)

    Returns list of 5 tuples:
        (X_in, X_out), each shape (n_samples, n_neurons)
    """
    systems = []
    for k in range(n_intervals-1): # should change
        X_in = data_flat[:, k, :]
        X_out = data_flat[:, k + 1, :]
        systems.append((X_in, X_out))
    return systems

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

        res = minimize(loss, x0=np.zeros(4), method="L-BFGS-B", bounds=[(0, 2), (-5, 5), (0, 2), (-5, 5)], options={"maxiter": 1000, "ftol": 1e-10, "gtol": 1e-7, "maxls": 50})
        params[k] = res.x

    return {"params": params}


import numpy as np
from sklearn.neural_network import MLPRegressor


import numpy as np
from sklearn.kernel_ridge import KernelRidge
import os
BIGDATA = os.environ.get("BIGDATA", os.path.expanduser("~/bigdata"))  # data root


##############################################
def run_one_repetition_metrics_both(data, split_seed, test_size=10, rel_sigma=0.01):
    
    path_iter = os.path.join(path_new, str(iteration_id))
    os.makedirs(path_iter, exist_ok=True)
    
    train, val, test, U_train, U_val, U_test  = split_train_val_test_uvar_linear_nonlinear(data,U ,random_seed=split_seed, val_size=10,test_size=10)
    
    train_flat = flatten_class_trial(train)
    val_flat = flatten_class_trial(val)
    test_flat = flatten_class_trial(test)
    U_train_flat = U_train.reshape(-1,3)
    U_val_flat = U_val.reshape(-1,3)
    U_test_flat = U_test.reshape(-1,3)
    
    train_mean = np.mean(train_flat, axis=0, keepdims=True)
    train_flat_0_mean = train_flat - train_mean
    val_flat_0_mean = val_flat - train_mean
    test_flat_0_mean = test_flat - train_mean
    
    train_systems = build_uvar_systems_linear_nonlinear(train_flat_0_mean)
    val_systems = build_uvar_systems_linear_nonlinear(val_flat_0_mean)
    test_systems = build_uvar_systems_linear_nonlinear(test_flat_0_mean)
    
    rmse_ar_vals   = np.zeros(number_of_dynamical_models, dtype=float)
    r2_ar_vals     = np.zeros(number_of_dynamical_models, dtype=float)
    
    rmse_mmse_vals = np.zeros(number_of_dynamical_models, dtype=float)
    r2_mmse_vals   = np.zeros(number_of_dynamical_models, dtype=float)
    
    AR = []
    MMSE = []
    FUSION_LINEAR = []
    FUSION_QUADRATIC = []
    FUSION_MMSE = []
    FUSION_GATED = []
    FUSION_MLP = []
    FUSION_KERNEL = []
    for sys_idx, ((X_in_train, X_out_train),(X_in_val, X_out_val), (X_in_test, X_out_test)) in enumerate(
        zip(train_systems, val_systems,test_systems)
    ):
        # ---------------- AR model ----------------
        A = fit_uvar_one_lag(X_in_train, X_out_train)
    
        y_pred_train_ar = predict_uvar(X_in_train, A)
        y_pred_test_ar  = predict_uvar(X_in_test, A)
    
        R2_AR = r2_uvar(X_in_test, X_out_test, A)
        AR.append(R2_AR)
    
        # ---------------- MMSE model ----------------
        mmse_model = fit_mmse_stim_to_neural(U_train_flat, X_out_train, rel_sigma=rel_sigma)
    
        y_pred_train_mmse = predict_mmse_stim_to_neural(U_train_flat, mmse_model)
        y_pred_test_mmse  = predict_mmse_stim_to_neural(U_test_flat, mmse_model)
    
        R2_MMSE = r2_from_pred(X_out_test, y_pred_test_mmse)
        MMSE.append(R2_MMSE)
    
        # ---------------- Linear fusion ----------------
        y_pred_val_ar  = predict_uvar(X_in_val, A)
        y_pred_val_mmse  = predict_mmse_stim_to_neural(U_val_flat, mmse_model)
        
        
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
    
   
        # ---------------- Gated nonlinear fusion ----------------
        fusion_gated = fit_gated_fusion(
            y_pred_val_ar,
            y_pred_val_mmse,
            X_out_val
        )
        y_pred_test_fusion_gated = predict_gated_fusion(
            fusion_gated,
            y_pred_test_ar,
            y_pred_test_mmse
        )
    
        R2_FUSION_GATED = r2_from_pred(X_out_test, y_pred_test_fusion_gated)
        FUSION_GATED.append(R2_FUSION_GATED)
        
        # ---------------- MLP nonlinear fusion ----------------
        # fusion_mlp = fit_mlp_fusion(
        #     y_pred_val_ar,
        #     y_pred_val_mmse,
        #     X_out_val
        # )
        # y_pred_test_fusion_mlp = predict_mlp_fusion(
        #     fusion_mlp,
        #     y_pred_test_ar,
        #     y_pred_test_mmse
        # )
    
        # R2_FUSION_MLP = r2_from_pred(X_out_test, y_pred_test_fusion_mlp)
        # FUSION_MLP.append(R2_FUSION_MLP)
        
        # ---------------- Kernel nonlinear fusion ----------------
        #fusion_kernel = fit_kernel_fusion(
        #    y_pred_val_ar,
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


    np.save(os.path.join(path_iter, f'AR.npy'), AR)
    np.save(os.path.join(path_iter, f'MMSE.npy'), MMSE)
    np.save(os.path.join(path_iter, f'FUSION_LINEAR.npy'), FUSION_LINEAR)
    np.save(os.path.join(path_iter, f'FUSION_GATED.npy'), FUSION_GATED)
    # np.save(os.path.join(path_iter, f'FUSION_MLP.npy'), FUSION_MLP)
    #np.save(os.path.join(path_iter, f'FUSION_KERNEL.npy'), FUSION_KERNEL)
    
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

path_class = os.path.join(path_br, f'linear_nonlinear_sweeping_window_improved')
os.makedirs(path_class, exist_ok=True)
data = np.load(os.path.join(path_class , f'data_{bin_size}.npy'),allow_pickle=True)   # shape: (n_classes, n_trials, 6, n_neurons)
U = np.load(os.path.join(path_class , f'U_{bin_size}.npy'),allow_pickle=True) 

n_classes, n_trials, n_intervals, n_neurons = data.shape
number_of_dynamical_models = n_intervals-1

path_new = os.path.join(path_class, f'bin_{bin_size}')
os.makedirs(path_new, exist_ok=True)


run_one_repetition_metrics_both(
    data,
    split_seed=10*iteration_id ,
    test_size=test_size,
    rel_sigma=rel_sigma
)
    

                            
