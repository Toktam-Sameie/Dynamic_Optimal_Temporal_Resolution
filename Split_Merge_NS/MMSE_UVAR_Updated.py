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
def fit_uvar_one_lag(X_in, X_out):

    n_samples, n_neurons = X_in.shape
    a = np.zeros(n_neurons)

    for k in range(n_neurons):
        x = X_in[:, k]
        y = X_out[:, k]

        # solve y ≈ a*x in least squares sense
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



import numpy as np

# ---------- metrics ----------
def rmse_uvar(X_in, X_out, A):
    """
    Overall RMSE across all samples and neurons.
    Lower is better.
    """
    X_pred = predict_uvar(X_in, A)
    return np.sqrt(np.mean((X_out - X_pred) ** 2))


# ---------- metrics ----------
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


def run_one_repetition_metrics_both(data, split_seed, test_size=10, rel_sigma=0.01):
    
    path_iter = os.path.join(path_new, str(iteration_id))
    os.makedirs(path_iter, exist_ok=True)
    
    train, test = split_train_test_uvar(data, random_seed=iteration_id, test_size=test_size)

    train_flat = flatten_class_trial(train)
    test_flat = flatten_class_trial(test)
    
    train_mean = np.mean(train_flat, axis=0, keepdims=True)
    train_flat_0_mean = train_flat - train_mean
    test_flat_0_mean = test_flat - train_mean


    train_systems = build_uvar_systems(train_flat_0_mean)
    test_systems = build_uvar_systems(test_flat_0_mean)

    rmse_ar_vals   = np.empty(number_of_dynamical_models, dtype=float)
    r2_ar_vals     = np.empty(number_of_dynamical_models, dtype=float)

    rmse_mmse_vals = np.empty(number_of_dynamical_models, dtype=float)
    r2_mmse_vals   = np.empty(number_of_dynamical_models, dtype=float)

    rmse_mmse_res_vals = np.empty(number_of_dynamical_models, dtype=float)
    r2_mmse_res_vals   = np.empty(number_of_dynamical_models, dtype=float)

    for sys_idx, ((X_in_train, X_out_train), (X_in_test, X_out_test)) in enumerate(
        zip(train_systems, test_systems)
    ):
        # ---------- AR ----------
        A = fit_uvar_one_lag(X_in_train, X_out_train)
        rmse_ar_vals[sys_idx] = rmse_uvar(X_in_test, X_out_test, A)
        r2_ar_vals[sys_idx]   = r2_uvar(X_in_test, X_out_test, A)

        # ---------- MMSE ----------
        mmse_model = fit_mmse_uvar_one_lag(X_in_train, X_out_train, rel_sigma=rel_sigma)
        rmse_mmse_vals[sys_idx] = rmse_mmse_uvar(X_in_test, X_out_test, mmse_model)
        r2_mmse_vals[sys_idx]   = r2_mmse_uvar(X_in_test, X_out_test, mmse_model)


        # ---------- MMSE RES----------
        X_pred_train = predict_uvar(X_in_train, A)
        X_out_train_residual = X_out_train - X_pred_train
        X_pred_test_ar = predict_uvar(X_in_test, A)

        mmse_model = fit_mmse_uvar_one_lag(X_in_train, X_out_train_residual, rel_sigma=rel_sigma)
        y_pred_test_residual = predict_mmse_uvar(X_in_test, mmse_model)

        
        rmse_mmse_res_vals[sys_idx] = rmse_from_pred(X_out_test, y_pred_test_residual +X_pred_test_ar )
        r2_mmse_res_vals[sys_idx] =  r2_from_pred(X_out_test, y_pred_test_residual +X_pred_test_ar )
        
        


    np.save(os.path.join(path_iter, f'rmse_ar_all_{bin_size}.npy'), rmse_ar_vals)
    np.save(os.path.join(path_iter, f'r2_ar_all_{bin_size}.npy'), r2_ar_vals)
    np.save(os.path.join(path_iter, f'rmse_mmse_all_{bin_size}.npy'), rmse_mmse_vals)
    np.save(os.path.join(path_iter, f'r2_mmse_all_{bin_size}.npy'), r2_mmse_vals)
    np.save(os.path.join(path_iter, f'rmse_mmse_res_all_{bin_size}.npy'), rmse_mmse_res_vals)
    np.save(os.path.join(path_iter, f'r2_mmse_res_all_{bin_size}.npy'), r2_mmse_res_vals)
    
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
iteration_id = int(sys.argv[3])
#########################################################################

# parts = directory_name.split("_")
# start_point = (int(parts[0]),int(parts[1])

bin_size = 25


# ---------- 1) load data ----------
Path = '../../bigdata/Optimization_problem/Split_Merge/'
Path = os.path.join(Path, 'Q_Q_thr')
os.makedirs(Path, exist_ok=True)

Path = os.path.join(Path, 'Gabors')
os.makedirs(Path, exist_ok=True)



    
Path_session = os.path.join(Path,str(session_id))
os.makedirs(Path_session, exist_ok=True)

path_br = os.path.join(Path_session, br)
os.makedirs(path_br, exist_ok=True)

# data = np.load(path_class + "data_25.npy")   # shape: (n_classes, n_trials, 6, n_neurons)

Data = []
for i in range(3):
    for j in range(3):

        path_class = os.path.join(path_br, f'{i}_{j}')
        os.makedirs(path_class, exist_ok=True)

        data = np.load(path_class + f'data_{bin_size}.npy')   # shape: (n_classes, n_trials, 6, n_neurons)
        Data.extend(data)
data = np.array(Data)

n_classes, n_trials, n_intervals, n_neurons = data.shape
number_of_dynamical_models = n_intervals-1

path_new = os.path.join(path_br, f'combined_zero_mean_version')
os.makedirs(path_new, exist_ok=True)


run_one_repetition_metrics_both(
    data,
    split_seed=iteration_id,
    test_size=test_size,
    rel_sigma=rel_sigma
)
    

                            
