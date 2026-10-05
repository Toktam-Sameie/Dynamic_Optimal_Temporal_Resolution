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
Path = BIGDATA + '/Optimization_problem/Split_Merge/Gabors/'
#Path = '../Optimization_problem/Split_Merge/Gabors/'

Path = os.path.join(Path,str(session_id))
os.makedirs(Path, exist_ok=True)

path_br = os.path.join(Path, br)
os.makedirs(path_br, exist_ok=True)

Data = []

for i in range(3):
    for j in range(3):
        directory_name = f'Initial_Data_{i}_{j}_order_classes'
        path_Initial_Data = os.path.join(path_br, directory_name)

        data_path = os.path.join(path_Initial_Data, "Data.npz")
        loaded = np.load(data_path)

        data_loaded = loaded['data']
        Data.extend(data_loaded)

data = np.array(Data)
############################################################################################ 


results = compute_total_entropy_pipeline(
    data=data[:,:,:,249:249+250],
    bin_size_ms=bin_size_ms,
    original_resolution_ms=1
)

total_entropy = results["total_entropy"]
#Noise_Entropy = results["noise_entropy_mean"]
#bin_edges_ms = results["bin_edges_ms"]

############################################################################################

Path = BIGDATA + '/Optimization_problem/Analysis/Neuropixel_Allen/Total_Entropy/'
Path = os.path.join(Path,str(session_id))
os.makedirs(Path, exist_ok=True)

path_br = os.path.join(Path, br)
os.makedirs(path_br, exist_ok=True)

#parts = directory_name.split("_")
#start_point = (int(parts[2]),int(parts[3]))

np.save(os.path.join(path_br, f"total_entropy_{bin_size_ms}_ms.npy"), total_entropy)
#np.save(os.path.join(path_br, f"Noise_Entropy_{bin_size_ms}_ms.npy"), Noise_Entropy)

