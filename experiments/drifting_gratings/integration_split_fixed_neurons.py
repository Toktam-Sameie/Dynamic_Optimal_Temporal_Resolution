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
import time
import warnings
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../..')))
from integration_split.core import (
    split_train_test_zero_mean,
    bin_and_flatten,
    bin_mean_duplicate_and_flatten,
    train_and_evaluate,
    error_for_bins_old,
    error_for_bins,
    random_bin_edges,
    merged_history_to_edges,
    float_history_to_edges,
    generate_split_point,
    how_many_times_to_split,
    step_0,
    step_1,
    step_2_right,
    step_2_left,
    save_split_round_result,
    step_3,
    integration_split_pipeline,
    run_integration_split_one_cluster_job,
    encode_decode_position,
    configure,
)
import os
BIGDATA = os.environ.get("BIGDATA", os.path.expanduser("~/bigdata"))  # data root
warnings.filterwarnings("ignore")
t1= time.time()
# =============================================================================
# DATA SPLITTING FOR YOUR 4D DATA
# =============================================================================
print('begining of the code')


# =============================================================================
# BINNING + CLASSIFIER
# =============================================================================


# =============================================================================
# BIN EDGE UTILITIES
# =============================================================================


# =============================================================================
# STEP 0 — INITIALIZATION
# =============================================================================


# =============================================================================
# STEP 1 — RANDOM MERGING
# =============================================================================


# =============================================================================
# STEP 2 RIGHT — PROGRESSIVE MERGING LEFT TO RIGHT
# =============================================================================


# =============================================================================
# STEP 2 LEFT — PROGRESSIVE MERGING RIGHT TO LEFT
# =============================================================================


# =============================================================================
# STEP 3 — SPLITTING
# =============================================================================


# =============================================================================
# FULL PIPELINE FOR ONE ITERATION
# =============================================================================


# =============================================================================
# RUN FUNCTION
# =============================================================================


############################################################################################ for cluster
print("Arguments passed to the script:", sys.argv)

# Get the job array index
session_id = int(sys.argv[1])
br = sys.argv[2]
frequency = int(sys.argv[3])
directory_name = sys.argv[4]
C_REG = float(sys.argv[5])
iteration_ID = int(sys.argv[6])
print('directory_name',directory_name)


# =============================================================================
# CONFIGURATION
# =============================================================================

RANDOM_SEED = 100 * iteration_ID

# For your 2-photon data, you said you want 15 test trials per class
TEST_SIZE_PER_CLASS = 5

# Logistic regression settings
MAX_ITER = 1000
#C_REG = 0.01

# Split-merge parameters
MERGE_ROUNDS = 10
MERGE_UP_TO_WIN = 5

SPLIT_ROUNDS = 50
SPLIT_NO_SPLIT_PATIENCE = 5
SPLIT_UP_TO_WIN = 3

# Initial random bin-width distribution
MU_BINS = 25.0
SIGMA_BINS = 4.0

###############################################################################################################################################

# Define the base path and create directories
Path = BIGDATA + '/Optimization_problem/Split_Merge/drifting_gratings_fixed_neurons/'
#Path = '../Optimization_problem/Split_Merge/Gabors/'

Path = os.path.join(Path, br)
os.makedirs(Path, exist_ok=True)

Path = os.path.join(Path,f'session_{session_id}')
os.makedirs(Path, exist_ok=True)

Path = os.path.join(Path,f'interval_minus250_500')
os.makedirs(Path, exist_ok=True)

Path = os.path.join(Path,f'frequency_{frequency}')
os.makedirs(Path, exist_ok=True)

path_Initial_Data = os.path.join(Path, directory_name)
os.makedirs(path_Initial_Data, exist_ok=True)


data_path = os.path.join(path_Initial_Data, "Data.npz")


loaded = np.load(data_path)

data = loaded['data']
Train_outputs = loaded['Train_outputs']
Test_outputs = loaded['Test_outputs'] 

y_train = Train_outputs
y_test = Test_outputs

#Train_outputs = [tuple(i) for i in Train_outputs]
#Test_outputs = [tuple(i) for i in Test_outputs]


parts = directory_name.split("_")
ci = int(parts[3])

#List_of_positions = []
#for i in range(3):
#    for j in range(3):
#        List_of_positions.append((start_point[0]+i*3,start_point[1]+j*3))


#encode_pos , decode_pos = encode_decode_position(List_of_positions)

#y_train = [encode_pos[i] for i in Train_outputs]
#y_test = [encode_pos[i] for i in Test_outputs]


# data = shuffle_spike_times_neuron_trial_independent(data,100*iteration_ID + 100)

num_neurons = data.shape[2]
############################################################################################
clf = LogisticRegression(
        penalty="l2",
        C=C_REG,
        warm_start=True,
        max_iter=MAX_ITER,
        random_state=RANDOM_SEED,
        solver="lbfgs",
        multi_class="multinomial")

# hand the run settings to the shared Integration-Split implementation
configure(
    MERGE_ROUNDS=MERGE_ROUNDS,
    MERGE_UP_TO_WIN=MERGE_UP_TO_WIN,
    MU_BINS=MU_BINS,
    RANDOM_SEED=RANDOM_SEED,
    SIGMA_BINS=SIGMA_BINS,
    SPLIT_NO_SPLIT_PATIENCE=SPLIT_NO_SPLIT_PATIENCE,
    SPLIT_ROUNDS=SPLIT_ROUNDS,
    SPLIT_UP_TO_WIN=SPLIT_UP_TO_WIN,
    TEST_SIZE_PER_CLASS=TEST_SIZE_PER_CLASS,
    clf=clf,
    y_test=y_test,
    y_train=y_train,
)


############################################################################################

print(f"Processing brain region: {br}")

# Set random seed using task ID and iteration ID
seed = 100 * iteration_ID +ci  # Ensure unique seed for each job
np.random.seed(seed)
rng = random.Random(seed)
# Define the base path and create directories
Path = BIGDATA + '/Optimization_problem/Split_Merge/drifting_gratings_fixed_neurons_results/'  # Define your base path
#Path = '../Optimization_problem/Split_Merge/Gabors/'

Path = os.path.join(Path, br)
os.makedirs(Path, exist_ok=True)

Path = os.path.join(Path,f'session_{session_id}')
os.makedirs(Path, exist_ok=True)


path_to_save = os.path.join(Path, f'No_StandartScaler_Mean_keep_dim_the_same_No_Penalty_warm_start_{C_REG}')
os.makedirs(path_to_save, exist_ok=True)


path_to_save = os.path.join(path_to_save, f'frequency_{frequency}')
os.makedirs(path_to_save, exist_ok=True)


path_to_save = os.path.join(path_to_save, f'class_{ci}')
os.makedirs(path_to_save, exist_ok=True)

save_path = os.path.join(
    path_to_save,
    f"split_merge_iteration_{iteration_ID}.pkl"
)


print('lets start.....')
results = run_integration_split_one_cluster_job(
    data=data,
    iteration_id=iteration_ID,
    save_path=save_path
)

print(f"Finished processing iteration {iteration_ID} for {br}")
print("Final edges:", results["final_edges"])
print("Final error:", results["final_error"])
t2= time.time()
print('total time for this job: ',t2-t1)
