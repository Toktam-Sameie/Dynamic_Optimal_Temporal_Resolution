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
        X_window = data[:, :, :, start:end].sum(axis=-1)

        # Flatten neurons and time into features
        # Shape: samples, neurons * window_size
        X = X_window.reshape(
            num_classes * num_trials,
            num_neurons
        )

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            stratify=y,
            random_state=split_seed,
        )

        clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                penalty=penalty,
                C=C,
                max_iter=max_iter,
                solver="lbfgs",
                multi_class="multinomial",
                random_state=split_seed,
            )
        )

        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)

        f1_over_time[wi] = f1_score(
            y_test,
            y_pred,
            average="macro"
        )

    return window_centers, f1_over_time


############################################################################################ for cluster
print("Arguments passed to the script:", sys.argv)

# Get the job array index
session_id = int(sys.argv[1])
br = sys.argv[2]

directory_name = sys.argv[3]
iteration_ID = int(sys.argv[4])
window_size = int(sys.argv[5])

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
    penalty="l2",
    C=1.0,
    max_iter=1000,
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

np.save(os.path.join(path_to_save, f"window_centers_{window_size}_ms.npy"), Signal_Entropy)
np.save(os.path.join(path_to_save, f"f1_over_time_{window_size}_ms.npy"), Noise_Entropy)


