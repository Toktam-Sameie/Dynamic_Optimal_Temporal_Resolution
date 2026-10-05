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
from integration_split.decodability_utils import (
    compute_sliding_window_f1,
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
iteration_ID = int(sys.argv[5])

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


window_centers, f1_over_time = compute_sliding_window_f1(
    data,
    window_size=window_size,
    step_size=1,
    test_size=0.2,
    split_seed=iteration_ID*100+42,
    penalty=None
)


Path = BIGDATA + '/Optimization_problem/Analysis/Neuropixel_Allen_gabor/Decodability/Spike_train/'  

Path = os.path.join(Path, br)
os.makedirs(Path, exist_ok=True)

Path = os.path.join(Path,f"session_{session_id}")
os.makedirs(Path, exist_ok=True)

parts = directory_name.split("_")
start_point = (int(parts[2]),int(parts[3]))

path_to_save = os.path.join(Path, f'class_{start_point[0]}_{start_point[1]}')
os.makedirs(path_to_save, exist_ok=True)

path_to_save = os.path.join(path_to_save, f'{iteration_ID:02d}')
os.makedirs(path_to_save, exist_ok=True)

np.save(os.path.join(path_to_save, f"window_centers_{window_size}_ms.npy"), window_centers)
np.save(os.path.join(path_to_save, f"f1_over_time_{window_size}_ms.npy"), f1_over_time)


print('done!')
