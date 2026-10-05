import os
import copy
import pickle
import numpy as np
from multiprocessing import Pool
import random
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
import sys
import warnings
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../..')))
from integration_split.signal_noise_correlation_utils import (
    autocorr_lags_1d,
    fit_discrete_decay,
    compute_class_level_beta_rho_pipeline,
)
import os
BIGDATA = os.environ.get("BIGDATA", os.path.expanduser("~/bigdata"))  # data root
warnings.filterwarnings("ignore")


############################################################################################ for cluster
print("Arguments passed to the script:", sys.argv)

# Get the job array index
session_id = int(sys.argv[1])
br = sys.argv[2]
window_size = int(sys.argv[3])


############################################################################################
Path = BIGDATA + '/Optimization_problem/IBL_Data/'
#Path = '../Optimization_problem/Split_Merge/Gabors/'

path_br = os.path.join(Path,br)
os.makedirs(path_br, exist_ok=True)

path_session = os.path.join(path_br, f'session_{session_id}')
os.makedirs(path_session, exist_ok=True)

min_trials = np.inf
min_neurons = np.inf

for cls in range(2):
    directory_name = f'classification_{cls}'
    path_Initial_Data = os.path.join(path_session, directory_name)
    data_path = os.path.join(path_Initial_Data, "Data.npy")

    data_loaded = np.load(data_path)
    #print(f"class {cls}, original shape: {data_loaded.shape}", flush=True)

    min_trials = min(min_trials, data_loaded.shape[1])
    min_neurons = min(min_neurons, data_loaded.shape[2])

min_trials = int(min_trials)
min_neurons = int(min_neurons)
print("Minimum trials:", min_trials, flush=True)
print(f"Minimum neurons: {min_neurons}", flush=True)

# ---------- Second pass: trim and extend ----------
Data = []
for cls in range(2):
    directory_name = f'classification_{cls}'
    path_Initial_Data = os.path.join(path_session, directory_name)
    data_path = os.path.join(path_Initial_Data, "Data.npy")

    data_loaded = np.load(data_path)

    # Trim trial axis to minimum
    data_loaded = data_loaded[:, :min_trials, :min_neurons, :]

    Data.extend(data_loaded)

data = np.array(Data)
############################################################################################

Path = BIGDATA + '/Optimization_problem/Analysis/IBL/Signal_Noise_Correlation/'  
path_br = os.path.join(Path,br)
os.makedirs(path_br, exist_ok=True)

path_session = os.path.join(path_br, str(session_id))
os.makedirs(path_session, exist_ok=True)

path_to_save = os.path.join(path_session, f'window_size_{window_size:02d}')
os.makedirs(path_to_save, exist_ok=True)

if window_size == 15:
    max_lag = 14
else:
    max_lag = 19

step_size = 1

compute_class_level_beta_rho_pipeline(
    path_to_save,
    data,
    window_size=window_size,
    step_size=step_size,
    max_lag=max_lag,
    min_lag_fit=1,
    demean=True
)

print('done!')


