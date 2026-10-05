import os
import time
import random
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import seaborn as sns
from numpy import linalg as LA
from numpy import unravel_index
from allensdk.core.brain_observatory_cache import BrainObservatoryCache
import pprint
import pandas as pd
import numpy as np
import h5py
from pathlib import Path
import matplotlib.pyplot as plt
import os
import time
import random
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import seaborn as sns
from numpy import linalg as LA
from numpy import unravel_index
from allensdk.brain_observatory.ecephys.ecephys_project_api.utilities import build_and_execute
from allensdk.brain_observatory.ecephys.ecephys_project_api.rma_engine import RmaEngine
from allensdk.brain_observatory.ecephys.ecephys_project_cache import EcephysProjectCache
from allensdk.brain_observatory.ecephys.stimulus_analysis.receptive_field_mapping import ReceptiveFieldMapping
from numpy import linalg as LA
import math
#import torch
from sklearn.neighbors import KernelDensity
from tqdm.auto import tqdm
import ast
import time
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.cluster import SpectralClustering
from sklearn.cluster import AgglomerativeClustering
from multiprocessing import Pool
from sklearn.neighbors import KernelDensity
from sklearn.metrics import confusion_matrix
from sklearn.metrics import precision_recall_fscore_support
from sklearn.ensemble import RandomForestClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import f1_score
import copy
from scipy.stats import pearsonr
from scipy.optimize import minimize
#import optuna
from scipy.stats import ttest_ind
import multiprocessing
import pickle
from sklearn.metrics import classification_report
import sys
import os
BIGDATA = os.environ.get("BIGDATA", os.path.expanduser("~/bigdata"))  # data root
############################################################################################ 

def spikes_bins_table(stim_time,bin_,unit_IDs,threshold = 1):
    
    start, end = stim_time
    bins = np.linspace(start, end+1, end+1 - start)
    bins_extracted = np.round(bins).astype(int)
    

    spikes_table = pd.DataFrame(0,columns=bins_extracted[:-1], index=unit_IDs)
    
    for t in range(len(bins_extracted)-1):
        #Unit_IDs_in_bin , Unit_IDs_counts = get_unitID_in_bin(time_bins[t],time_bins[t+1],info_unit_spike)
        
        Unit_IDs_counts = Raw_counts(len(unit_IDs),bins_extracted[t],bins_extracted[t+1])
        counts = dict(zip(unit_IDs, Unit_IDs_counts))
    
        # Update spikes_table
        for u, count in counts.items():
            spikes_table.loc[u, bins_extracted[t]] = count

    return spikes_table

def Raw_counts(no_of_cell,start_time,end_time):
    counts = np.zeros(no_of_cell, dtype=float)
    # Iterate over the indices and the time interval (x to y)
    for ind in range(no_of_cell): 
        counts[ind] = np.mean(dff_traces[ind, start_time:end_time])
    return(counts)
    
def preparing_raw_data_whole_data_combo(orientation):  # for combined frequency
    
    index = List_of_orientations.index(orientation)
    # list_of_time_same_orientaton = list(timings_array[index])
    list_of_stims_same_orientation = grouped_by_ori.get_group(orientation).index.tolist()
    total_samples = len(list_of_stims_same_orientation)

    if total_samples != 75:
        missing_samples = 75 - total_samples
        for i in range(missing_samples):
            list_of_stims_same_orientation.append(list_of_stims_same_orientation[-i-1])
        
    if orientation == stim1:
        list_of_stims_same_orientation.remove(index1)
        list_of_stims_same_orientation.append(list_of_stims_same_orientation[-2])

    if orientation == stim2:
        list_of_stims_same_orientation.remove(index2)
        list_of_stims_same_orientation.append(list_of_stims_same_orientation[-2])



    K_test = 15
    K_train = 60
    
    Test_outputs = [orientation]*K_test
    Train_outputs = [orientation]*K_train
    data = [] 
    
    for  stim_id in list_of_stims_same_orientation:
        
        start_frame = scene_presentations.loc[stim_id-1, 'start']
        end_frame   = scene_presentations.loc[stim_id-1, 'end']


        spikes_table_previous = spikes_bins_table((start_frame,end_frame),bin_,unit_IDs)
#         print('prev',spikes_table_previous.shape)
        
        start_frame = scene_presentations.loc[stim_id, 'start']
        end_frame   = scene_presentations.loc[stim_id, 'end']

        spikes_table_current = spikes_bins_table((start_frame,end_frame),bin_,unit_IDs)
#         print('cur', spikes_table_current.shape)
        
        spikes_table_all = pd.concat([spikes_table_previous, spikes_table_current], axis=1)
        data.append(spikes_table_all.to_numpy())

    data_cropped = [
        sample[:, 10:170]
        for sample in data
    ]
    Data = np.array(data_cropped)
    return Data , Train_outputs , Test_outputs


def preparing_raw_data_whole_data(orientation): # for single frequency
    
    index = List_of_orientations.index(orientation)
    # list_of_time_same_orientaton = list(timings_array[index])
    list_of_stims_same_orientation = grouped_by_sth.get_group(orientation).index.tolist()
    total_samples = len(list_of_stims_same_orientation)

    if total_samples != 15:
        missing_samples = 15 - total_samples
        for i in range(missing_samples):
            list_of_stims_same_orientation.append(list_of_stims_same_orientation[-i-1])
        
    if index1 in list_of_stims_same_orientation:
        list_of_stims_same_orientation.remove(index1)
        list_of_stims_same_orientation.append(list_of_stims_same_orientation[-2])

    if index2 in list_of_stims_same_orientation:
        list_of_stims_same_orientation.remove(index2)
        list_of_stims_same_orientation.append(list_of_stims_same_orientation[-2])



    K_test = 5
    K_train = 10
    
    Test_outputs = [orientation]*K_test
    Train_outputs = [orientation]*K_train
    data = [] 
    
    for  stim_id in list_of_stims_same_orientation:
        
        start_frame = scene_presentations.loc[stim_id-1, 'start']
        end_frame   = scene_presentations.loc[stim_id-1, 'end']


        spikes_table_previous = spikes_bins_table((start_frame,end_frame),bin_,unit_IDs)
#         print('prev',spikes_table_previous.shape)
        
        start_frame = scene_presentations.loc[stim_id, 'start']
        end_frame   = scene_presentations.loc[stim_id, 'end']

        spikes_table_current = spikes_bins_table((start_frame,end_frame),bin_,unit_IDs)
#         print('cur', spikes_table_current.shape)

        start_frame = scene_presentations.loc[stim_id+1, 'start']
        end_frame   = scene_presentations.loc[stim_id+1, 'end']
        
       	spikes_table_next = spikes_bins_table((start_frame,end_frame),bin_,unit_IDs)
        

        spikes_table_all = pd.concat([spikes_table_previous, spikes_table_current,spikes_table_next], axis=1)
        data.append(spikes_table_all.to_numpy())

    data_cropped = [
        sample[:, 10:170]
        for sample in data
    ]
    Data = np.array(data_cropped)
    return Data , Train_outputs , Test_outputs


def Multiprocessing_whole_data(func_name,input_):


    with Pool(32) as p:
        Data  = []
        Train_outputs = []
        Test_outputs = []
        results = p.imap(func_name, input_)
        for  data , train_outputs, test_outputs in results:
            Data.append(data) 
            Train_outputs.extend(train_outputs)
            Test_outputs.extend(test_outputs)
    return Data , np.array(Train_outputs) , np.array(Test_outputs)


############################################################################################ 
print("Arguments passed to the script:", sys.argv)

# Get the job array index
BR = sys.argv[1]
session_id = int(sys.argv[2])
# directory_name = sys.argv[3]
# iteration_ID = int(sys.argv[4])



############################################################################################
# output_dir = BIGDATA + '/ecephys_cache_dir/'
# output_dir = 'two-photon_cache_dir/'
output_dir = BIGDATA + '/two-photon_cache_dir/'
# All structures 
cache =  BrainObservatoryCache(
    manifest_file=str(Path(output_dir) / 'brain_observatory_manifest.json'))

# Download a list of all targeted areas 
targeted_structures = cache.get_all_targeted_structures()
print("all targeted structures: " + str(targeted_structures))





# All experiments with Drifting Grating
import allensdk.brain_observatory.stimulus_info as stim_info
exps = cache.get_ophys_experiments(stimuli=[stim_info.DRIFTING_GRATINGS])




br_exps = cache.get_ophys_experiments(
    stimuli=[stim_info.DRIFTING_GRATINGS],
    targeted_structures=[BR]
)

br_experiment_ids = [exp['id'] for exp in br_exps]

print(br_experiment_ids)
session = cache.get_ophys_experiment_data(br_experiment_ids[session_id])


############################################################################################ single freq



scene_presentations = session.get_stimulus_table("drifting_gratings")

# timings_array = extract_time_orientation_timings(scene_presentations)   #stimulus_table("drifting")  

List_of_temporal_frequency = sorted(scene_presentations['temporal_frequency'].dropna().unique())
print(f'temporal_frequency: {List_of_temporal_frequency}')

grouped_by_temporal_frequency = scene_presentations.dropna().groupby('temporal_frequency')


List_of_orientations = sorted(scene_presentations['orientation'].dropna().unique()) 
print(f'orientations: {List_of_orientations}')




unit_IDs = session.get_cell_specimen_ids()
num_of_neurons = len(unit_IDs)
print(f'num_of_neurons: {num_of_neurons}')



# t,raw_traces = session.get_fluorescence_traces()
t, dff_traces = session.get_dff_traces()

# -------------------------------------------------------------------------
# NEW: keep only experiments with at least 100 neurons.
# If there are 100-199 neurons -> generate 1 saved dataset/session.
# If there are 200-299 neurons -> generate 2 saved datasets/sessions.
# If there are 300-399 neurons -> generate 3 saved datasets/sessions, etc.
# Each generated dataset uses exactly 100 neurons. Extra neurons below the next
# 100-neuron block are ignored.
# -------------------------------------------------------------------------
NEURONS_PER_GENERATED_SESSION = 100
num_generated_sessions = num_of_neurons // NEURONS_PER_GENERATED_SESSION

if num_generated_sessions == 0:
    print(f'Skipping experiment {br_experiment_ids[session_id]} because it has fewer than 100 neurons ({num_of_neurons}).')
    sys.exit(0)

full_unit_IDs = unit_IDs.copy()
full_dff_traces = dff_traces.copy()

stim1 = scene_presentations['orientation'].dropna().iloc[0]
stim2 = scene_presentations['orientation'].dropna().iloc[-1]

index1 = scene_presentations.index[0]
index2 = scene_presentations.index[-1]

print(f"Number of {BR} drifting-grating experiments:", len(br_experiment_ids))



############################################################################################ 

# Define the base path and create directories
base_Path = BIGDATA + '/Optimization_problem/Split_Merge/2_photon_fixed_neurons/'  # Define your base path
# base_Path = './Optimization_problem/'
base_Path = os.path.join(base_Path,'drifting_gratings')
os.makedirs(base_Path, exist_ok=True)

list_of_frequencies = [1, 2, 4, 8, 15]
dict_class = {
'class_0' : [0,45,90,135],
'class_1' : [180,225,270,315]
}

bin_ = 60

for generated_session_id in range(num_generated_sessions):
    neuron_start = generated_session_id * NEURONS_PER_GENERATED_SESSION
    neuron_end = neuron_start + NEURONS_PER_GENERATED_SESSION

    # NEW: overwrite these globals for the current 100-neuron generated session.
    # The existing functions can stay unchanged because they already use unit_IDs
    # and dff_traces globally.
    unit_IDs = full_unit_IDs[neuron_start:neuron_end]
    dff_traces = full_dff_traces[neuron_start:neuron_end, :]

    print(
        f'Generating dataset {generated_session_id + 1}/{num_generated_sessions} '
        f'using neurons {neuron_start}:{neuron_end} '
        f'from experiment {br_experiment_ids[session_id]}'
    )

    # Keep the directory structure almost the same, but add a suffix only when
    # one real Allen experiment produces multiple 100-neuron generated sessions.
    generated_experiment_id = f'session_{session_id}'
    if num_generated_sessions > 1:
        generated_experiment_id = f'session_{session_id}_generated_session_{generated_session_id}'

    path_br = os.path.join(base_Path, BR)
    os.makedirs(path_br, exist_ok=True)

    path_session = os.path.join(path_br, generated_experiment_id)
    os.makedirs(path_session, exist_ok=True)


    for frequency in list_of_frequencies :
        path_freq = os.path.join(path_session, f'frequency_{frequency}')
        os.makedirs(path_freq, exist_ok=True)
        
        frequency_group = grouped_by_temporal_frequency.get_group(frequency)
        grouped_by_sth = frequency_group.groupby('orientation')


        directory_name_or = 'Initial_Data_class_i'
        for ci in range(2):
            directory_name = directory_name_or.replace('_i',f'_{ci}')
            list_of_orientations = dict_class[f'class_{ci}']
            
        
                
            path_Initial_Data = os.path.join(path_freq, directory_name)
            os.makedirs(path_Initial_Data, exist_ok=True)
            
            data , Train_outputs , Test_outputs = Multiprocessing_whole_data(preparing_raw_data_whole_data,list_of_orientations)
        
        
            np.savez(os.path.join(path_Initial_Data, 'Data.npz'), data=data, Train_outputs=Train_outputs, Test_outputs=Test_outputs)

print('succesful')

