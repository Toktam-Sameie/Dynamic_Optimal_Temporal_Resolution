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
frequency = int(sys.argv[3])
window_size = int(sys.argv[4])


############################################################################################
# Define the base path and create directories
Path = BIGDATA + '/Optimization_problem/Split_Merge/2_photon/'
Path = os.path.join(Path,'drifting_gratings')
os.makedirs(Path, exist_ok=True)


Path = os.path.join(Path, br)
os.makedirs(Path, exist_ok=True)

Path = os.path.join(Path,f'session_{session_id}')
os.makedirs(Path, exist_ok=True)


path_freq = os.path.join(Path, f'frequency_{frequency}')
os.makedirs(path_freq, exist_ok=True)

Data = []
for i in range(2):
    directory_name = f'Initial_Data_class_{i}'
    path_Initial_Data = os.path.join(path_freq, directory_name)
    os.makedirs(path_Initial_Data, exist_ok=True)
    data_path = os.path.join(path_Initial_Data, "Data.npz")
    if os.path.exists(data_path):
        loaded = np.load(data_path)
        data_loaded = loaded['data']
        Data.extend(data_loaded)

data = np.array(Data)
############################################################################################

Path = BIGDATA + '/Optimization_problem/Analysis/2_photon/Signal_Noise_Correlation/'  
path_br = os.path.join(Path,br)
os.makedirs(path_br, exist_ok=True)

path_session = os.path.join(path_br, f'session_{session_id}')
os.makedirs(path_session, exist_ok=True)

path_freq = os.path.join(path_session, f'frequency_{frequency}')
os.makedirs(path_freq, exist_ok=True)

path_to_save = os.path.join(path_freq, f'window_size_{window_size:02d}')
os.makedirs(path_to_save, exist_ok=True)

max_lag =  window_size -1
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


