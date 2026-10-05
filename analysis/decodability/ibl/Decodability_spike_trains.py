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
BIGDATA = os.environ.get("BIGDATA", os.path.expanduser("~/bigdata"))  # data root
warnings.filterwarnings("ignore")

def compute_sliding_window_f1(
    data,
    window_size=10,
    step_size=1,
    test_size=0.2,
    split_seed=0,
    penalty="l2",
    C=1.0,
    max_iter=1000,
):
    
    num_classes, num_trials, num_neurons, num_timepoints = data.shape

    starts = np.arange(0, num_timepoints - window_size + 1, step_size)
    ends = starts + window_size
    window_centers = starts + window_size // 2

    num_windows = len(starts)
    f1_over_time = np.zeros(num_windows)

    # Labels: class identity for each trial
    y = np.repeat(np.arange(num_classes), num_trials)

    # One fixed split seed for this repeat/job


    for wi, (start, end) in enumerate(zip(starts, ends)):

        # Keep full spike train inside the sliding window
        # Shape: classes, trials, neurons, window_size
        X_window = data[:, :, :, start:end]

        # Flatten neurons and time into features
        # Shape: samples, neurons * window_size
        X = X_window.reshape(
            num_classes * num_trials,
            num_neurons * window_size
        )

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            stratify=y,
            random_state=split_seed,
        )

        clf = LogisticRegression(
                penalty=penalty,
                C=C,
                max_iter=max_iter,
                solver="lbfgs",
                multi_class="multinomial",
                random_state=split_seed,
            )

        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)

        f1_over_time[wi] = f1_score(
            y_test,
            y_pred,
            average="macro"
        )

    return window_centers, f1_over_time

def load_fixed_data(session_id, br, directory_name):
    """
    Load one fixed IBL dataset for one job.

    Expected input folder:
        DATA_ROOT / br / session_{session_id} / directory_name /
            Fixed_Data_30_random_neurons_50_trials / Data.npy

    There is no generated-session loop here. Different session_{i} folders
    should be handled by different cluster jobs / sh-file arguments.
    """
    data_path = os.path.join(
        DATA_ROOT,
        br,
	f'session_{session_id}',
        directory_name,
        'Data.npy'
    )

    if not os.path.exists(data_path):
        raise FileNotFoundError(f'Fixed data not found: {data_path}')

    data = np.load(data_path)
    print(f'Loaded fixed data: {data_path}', flush=True)
    print(f'Fixed data shape: {data.shape}', flush=True)

    expected_prefix = (2, N_TRIALS_PER_CLASS_KEEP, N_NEURONS_KEEP)
    if data.shape[:3] != expected_prefix:
        raise RuntimeError(
            f'Expected data shape to start with {expected_prefix}, got {data.shape}'
        )

    return data, data_path

############################################################################################ for cluster
print("Arguments passed to the script:", sys.argv)

# Get the job array index
session_id = int(sys.argv[1])
br = sys.argv[2]
window_size = int(sys.argv[3])
C_REG = float(sys.argv[4])
directory_name = sys.argv[5]
iteration_ID = int(sys.argv[6])

############################################################################################
#Path = BIGDATA + '/Optimization_problem/IBL_Data/'
##Path = '../Optimization_problem/Split_Merge/Gabors/'

#path_br = os.path.join(Path,br)
#os.makedirs(path_br, exist_ok=True)

#path_session = os.path.join(path_br, f'session_{session_id}')
#os.makedirs(path_session, exist_ok=True)

#min_trials = np.inf
#min_neurons = np.inf

#for cls in range(2):
#    directory_name = f'classification_{cls}'
#    path_Initial_Data = os.path.join(path_session, directory_name)
#    data_path = os.path.join(path_Initial_Data, "Data.npy")

#    data_loaded = np.load(data_path)
#    #print(f"class {cls}, original shape: {data_loaded.shape}", flush=True)

#    min_trials = min(min_trials, data_loaded.shape[1])
#    min_neurons = min(min_neurons, data_loaded.shape[2])

#min_trials = int(min_trials)
#min_neurons = int(min_neurons)
#print("Minimum trials:", min_trials, flush=True)
#print(f"Minimum neurons: {min_neurons}", flush=True)

# ---------- Second pass: trim and extend ----------
#Data = []

#for cls in range(2):
#    directory_name = f'classification_{cls}'
#    path_Initial_Data = os.path.join(path_session, directory_name)
#    data_path = os.path.join(path_Initial_Data, "Data.npy")

#    data_loaded = np.load(data_path)

#    # Trim trial axis to minimum
#    data_loaded = data_loaded[:, :min_trials, :min_neurons, :]

#    Data.extend(data_loaded)

#data = np.array(Data)
############################################################################################
DATA_ROOT = BIGDATA + '/Optimization_problem/IBL_Data_Fixed_Neurons/'
N_NEURONS_KEEP = 30
N_TRIALS_PER_CLASS_KEEP = 25
data, data_path = load_fixed_data(session_id=session_id, br=br, directory_name=directory_name)

############################################################################################

window_centers, f1_over_time = compute_sliding_window_f1(
    data,
    window_size=window_size,
    step_size=1,
    test_size=0.2,
    split_seed=iteration_ID*100+42,
    penalty="l2",
    C=C_REG
)





Path = BIGDATA + f'/Optimization_problem/Analysis/IBL/Decodability_fixed_neurons/Spike_train_C_REG_{C_REG}/'  
path_br = os.path.join(Path,br)
os.makedirs(path_br, exist_ok=True)

path_session = os.path.join(path_br, str(session_id))
os.makedirs(path_session, exist_ok=True)

path_dir = os.path.join(path_session, directory_name)
os.makedirs(path_dir, exist_ok=True)

path_to_save = os.path.join(path_dir, f'{iteration_ID:02d}')
os.makedirs(path_to_save, exist_ok=True)

np.save(os.path.join(path_to_save, f"window_centers_{window_size}_ms.npy"), window_centers)
np.save(os.path.join(path_to_save, f"f1_over_time_{window_size}_ms.npy"), f1_over_time)


print('done!')
