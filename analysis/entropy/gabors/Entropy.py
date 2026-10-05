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
)
import os
BIGDATA = os.environ.get("BIGDATA", os.path.expanduser("~/bigdata"))  # data root


    
    


############################################################################################ for cluster
print("Arguments passed to the script:", sys.argv)

# Get the job array index
session_id = int(sys.argv[1])
br = sys.argv[2]

directory_name = sys.argv[3]
bin_size_ms = int(sys.argv[4])
print('directory_name',directory_name)


############################################################################################ 
############################################################################################

Path = BIGDATA + '/Optimization_problem/Split_Merge/Gabors_fixed_neurons/'
#Path = '../Optimization_problem/Split_Merge/Gabors/'

Path = os.path.join(Path, br)
os.makedirs(Path, exist_ok=True)

Path = os.path.join(Path, f"session_{session_id}")
os.makedirs(Path, exist_ok=True)

path_Initial_Data = os.path.join(Path, directory_name)
os.makedirs(path_Initial_Data, exist_ok=True)


data_path = os.path.join(path_Initial_Data, "Data.npz")


loaded = np.load(data_path)

data = loaded['data']
############################################################################################ 


results = compute_signal_noise_entropy(
    data=data,
    bin_size_ms=bin_size_ms,
    original_resolution_ms=1,
    round_decimals=2
)

Signal_Entropy = results["signal_entropy"]
Noise_Entropy = results["noise_entropy_mean"]
bin_edges_ms = results["bin_edges_ms"]

############################################################################################

Path = BIGDATA + '/Optimization_problem/Analysis/Neuropixel_Allen_gabor/Entropy/'
#Path = os.path.join(Path,str(session_id))
#os.makedirs(Path, exist_ok=True)

Path = os.path.join(Path, br)
os.makedirs(Path, exist_ok=True)

Path = os.path.join(Path,f"session_{session_id}")
os.makedirs(Path, exist_ok=True)

parts = directory_name.split("_")
start_point = (int(parts[2]),int(parts[3]))

path_to_save = os.path.join(Path, f'class_{start_point[0]}_{start_point[1]}')
os.makedirs(path_to_save, exist_ok=True)

np.save(os.path.join(path_to_save, f"Signal_Entropy_{bin_size_ms}_ms.npy"), Signal_Entropy)
np.save(os.path.join(path_to_save, f"Noise_Entropy_{bin_size_ms}_ms.npy"), Noise_Entropy)
