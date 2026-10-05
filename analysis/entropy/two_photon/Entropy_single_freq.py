import numpy as np
import matplotlib.pyplot as plt
import sys
import warnings
import pickle
import os
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../..')))
from integration_split.entropy_utils import (
    bin_spike_data,
    empirical_entropy,
    empirical_entropy_discrete,
    compute_noise_entropy,
    compute_signal_entropy,
    compute_signal_noise_entropy,
    bin_calcium_data,
    make_fixed_width_edges,
    compute_total_entropy_calcium_fixed_width_bins,
    compute_total_entropy_calcium,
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
bin_size_ms = int(sys.argv[4])
#print('directory_name',directory_name)


###############################################################################################################################################

# Define the base path and create directories
Path = BIGDATA + '/Optimization_problem/Split_Merge/2_photon_fixed_neurons/'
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


##########################################################################################################################################

results = compute_total_entropy_calcium(
    data=data[:,:,:,50:50+60],
    bin_size_ms=bin_size_ms
)

#Signal_Entropy = results["signal_entropy"]
#Noise_Entropy = results["noise_entropy_mean"]
#bin_edges_ms = results["bin_edges_ms"]
total_entropy = results["total_entropy"]

############################################################################################

Path = BIGDATA + '/Optimization_problem/Analysis/2_photon/Total_Entropy_NEW/'

Path = os.path.join(Path,str(br))
os.makedirs(Path, exist_ok=True)

path_session = os.path.join(Path, f'session_{session_id}')
os.makedirs(path_session, exist_ok=True)

path_freq = os.path.join(path_session, f'frequency_{frequency}')
os.makedirs(path_freq, exist_ok=True)

#np.save(os.path.join(path_to_save, f"Signal_Entropy_{bin_size_ms}_ms.npy"), Signal_Entropy)
#np.save(os.path.join(path_to_save, f"Noise_Entropy_{bin_size_ms}_ms.npy"), Noise_Entropy)
np.save(os.path.join(path_freq, f"total_entropy_{bin_size_ms}_ms.npy"), total_entropy)
print('done')
