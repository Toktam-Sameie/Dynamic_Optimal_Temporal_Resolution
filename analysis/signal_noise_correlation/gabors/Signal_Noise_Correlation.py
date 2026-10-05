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

directory_name = sys.argv[3]
window_size = int(sys.argv[4])
############################################################################################

Path = BIGDATA + '/Optimization_problem/Split_Merge/Gabors/'
#Path = '../Optimization_problem/Split_Merge/Gabors/'

Path = os.path.join(Path,str(session_id))
os.makedirs(Path, exist_ok=True)

path_br = os.path.join(Path, br)
os.makedirs(path_br, exist_ok=True)


path_Initial_Data = os.path.join(path_br, directory_name)
os.makedirs(path_Initial_Data, exist_ok=True)


data_path = os.path.join(path_Initial_Data, "Data.npz")


loaded = np.load(data_path)

data = loaded['data']

############################################################################################
if window_size == 15:
    max_lag = 14
else:
    max_lag = 19

step_size = 1

Path = BIGDATA + '/Optimization_problem/Analysis/Neuropixel_Allen/Signal_Noise_Correlation/'  
Path = os.path.join(Path,str(session_id))
os.makedirs(Path, exist_ok=True)

path_br = os.path.join(Path, br)
os.makedirs(path_br, exist_ok=True)

parts = directory_name.split("_")
start_point = (int(parts[2]),int(parts[3]))

path_to_save = os.path.join(path_br, f'class_{start_point[0]}_{start_point[1]}')
os.makedirs(path_to_save, exist_ok=True)

path_to_save = os.path.join(path_to_save, f'window_size_{window_size:02d}')
os.makedirs(path_to_save, exist_ok=True)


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


