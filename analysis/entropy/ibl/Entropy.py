import numpy as np
import matplotlib.pyplot as plt
import os
import copy
import pickle
from multiprocessing import Pool
import random
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import sys
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../..')))
from integration_split.entropy_utils import (
    bin_spike_data,
    empirical_entropy,
    compute_noise_entropy,
    compute_signal_entropy,
    compute_signal_noise_entropy,
    compute_total_entropy,
    compute_total_entropy_pipeline,
)
import os
BIGDATA = os.environ.get("BIGDATA", os.path.expanduser("~/bigdata"))  # data root


    
    


############################################################################################ for cluster
print("Arguments passed to the script:", sys.argv)

# Get the job array index
session_id = int(sys.argv[1])
br = sys.argv[2]

#directory_name = sys.argv[3]
bin_size_ms = int(sys.argv[3])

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


results = compute_total_entropy_pipeline(
    data=data,
    bin_size_ms=bin_size_ms,
    original_resolution_ms=1
)

#Signal_Entropy = results["signal_entropy"]
#Noise_Entropy = results["noise_entropy_mean"]
#bin_edges_ms = results["bin_edges_ms"]
total_entropy = results["total_entropy"]
############################################################################################

Path = BIGDATA + '/Optimization_problem/Analysis/IBL/Total_Entropy/'

path_br = os.path.join(Path, br)
os.makedirs(path_br, exist_ok=True)

path_session = os.path.join(path_br,str(session_id))
os.makedirs(path_session, exist_ok=True)

#parts = directory_name.split("_")
#start_point = (int(parts[2]),int(parts[3]))

np.save(os.path.join(path_session, f"total_entropy_{bin_size_ms}_ms.npy"), total_entropy)
#np.save(os.path.join(path_session, f"Signal_Entropy_{bin_size_ms}_ms.npy"), Signal_Entropy)
#np.save(os.path.join(path_session, f"Noise_Entropy_{bin_size_ms}_ms.npy"), Noise_Entropy)

print('Done!')
