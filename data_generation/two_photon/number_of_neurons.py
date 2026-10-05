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
import sys
import warnings
#warnings.filterwarnings("ignore")

found_any = False

Path = os.path.expanduser('~/bigdata/Optimization_problem/Split_Merge/2_photon/')
Path = os.path.join(Path, 'drifting_gratings')

for br in ['VISp', 'VISal', 'VISam', 'VISl', 'VISpm', 'VISrl']:

    Path_b = os.path.join(Path, str(br))

    for session_id in range(20):

        Path_s = os.path.join(Path_b, f'session_{session_id}')
        path_freq = os.path.join(Path_s, 'combined_frequency')

        for ci in range(2):

            path_Initial_Data = os.path.join(path_freq, f'Initial_Data_class_{ci}')
            data_path = os.path.join(path_Initial_Data, "Data.npz")

            if os.path.exists(data_path):
                found_any = True

                try:
                    with np.load(data_path) as loaded:

                        if 'data' not in loaded.files:
                            continue

                        data = loaded['data']

                    num_neurons = data.shape[2]

                    print(
                        f'session: {session_id}, br: {br}, class: {ci}, '
                        f'num_neurons: {num_neurons}',
                        flush=True
                    )

                except Exception:
                    continue
