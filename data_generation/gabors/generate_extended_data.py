import os
import time
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from numpy import linalg as LA
from numpy import unravel_index
from allensdk.brain_observatory.ecephys.ecephys_project_api.utilities import build_and_execute
from allensdk.brain_observatory.ecephys.ecephys_project_api.rma_engine import RmaEngine
from allensdk.brain_observatory.ecephys.ecephys_project_cache import EcephysProjectCache
from allensdk.brain_observatory.ecephys.stimulus_analysis.receptive_field_mapping import ReceptiveFieldMapping
from numpy import linalg as LA
import math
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
import copy
from scipy.stats import pearsonr
from scipy.stats import ttest_ind
import multiprocessing
import pickle
import argparse
import os
from sklearn.model_selection import train_test_split
import sys
import fcntl
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../..')))
from integration_split.data_generation_utils import (
    Wilcoxon_signed_rank,
    encode_decode_position,
    spikes_bins_table,
    get_unitID_in_bin,
    Multiprocessing_whole_data,
)
# np.random.seed(42)

print('-----------Hi Toki--------------')


eligible_brain_regions = ['VISp','VISam', 'VISal', 'VISrl', 'VISmma','VISpm', 'VISl','VISli','CA1', 'CA2', 'CA3','SUB', 'ProS','DG','TH', 'LP', 'LGv', 'LGd', 'PP', 'PIL', 'MGv', 'PO', 'Eth', 'POL','APN','ZI'
,'VPL', 'IGL',' SGN', 'VPN', 'LD', 'POT','MRN', 'MB', 'NOT','PPT','OP','SCig']


def whole_brain_regions_check(brain_regions):
    br_regions = []
    for br in brain_regions:
        if br not in eligible_brain_regions:
            continue
        brain_region_units = session.units[session.units["ecephys_structure_acronym"] == br]
        spikes = session.presentationwise_spike_times(
            stimulus_presentation_ids=scene_presentations.index.values,
            unit_ids=brain_region_units.index.values[:]
        )

        if not spikes.empty:
            br_regions.append(br)
            
    return br_regions

from scipy.stats import wilcoxon
import os
BIGDATA = os.environ.get("BIGDATA", os.path.expanduser("~/bigdata"))  # data root


################################################################################################################


def spikes_diff_brain_region(brain_regions):
    spikes = pd.DataFrame()
    for br in brain_regions:
        brain_region_units = session.units[session.units["ecephys_structure_acronym"] == br]

        spikes_br = session.presentationwise_spike_times(
            stimulus_presentation_ids=scene_presentations.index.values,
            unit_ids=brain_region_units.index.values[:]
        )
        if not spikes_br.empty:
#             print('this brain region in included: ',br)
            spikes = pd.concat([spikes, spikes_br], axis=0)

    return spikes

def preparing_raw_data_extended_version_whole_data_5_trials(pos):
    K_test = 10
    K_train = 35

    list_of_stim_same_pos = list(grouped_by_Position.get_group(pos))
    if pos == stim1:
        list_of_stim_same_pos.remove(1)
        list_of_stim_same_pos.append(list_of_stim_same_pos[0])
        Test_outputs = [pos]*(K_test)
        Train_outputs = [pos]*(K_train)
        
    if pos == stim2:
        list_of_stim_same_pos.remove(2)
        list_of_stim_same_pos.append(list_of_stim_same_pos[0])
        Test_outputs = [pos]*(K_test)
        Train_outputs = [pos]*(K_train)
        
    elif pos == stim3:
        list_of_stim_same_pos.remove(3644)
        list_of_stim_same_pos.append(list_of_stim_same_pos[0])
        Test_outputs = [pos]*(K_test)
        Train_outputs = [pos]*(K_train)
        
    elif pos == stim4:
        list_of_stim_same_pos.remove(3645)
        list_of_stim_same_pos.append(list_of_stim_same_pos[0])
        Test_outputs = [pos]*(K_test)
        Train_outputs = [pos]*(K_train)
        
    else:
        Test_outputs = [pos]*K_test
        Train_outputs = [pos]*K_train

    data = [] #np.zeros((len(list_of_stim_same_pos),1))

    
    indx_lower_bound = int(lower_bound/bin_)
    indx_upper_bound = int(upper_bound/bin_)


    for stim in list_of_stim_same_pos:
        # Now I should assign 1 to units which in a specific time bin have spiked 
        
        info_unit_spike_next2 = spikes[spikes['stimulus_presentation_id']==stim+2]
        info_unit_spike_next = spikes[spikes['stimulus_presentation_id']==stim+1]
        info_unit_spike_current = spikes[spikes['stimulus_presentation_id']==stim]
        info_unit_spike_previous = spikes[spikes['stimulus_presentation_id']==stim-1]
        info_unit_spike_previous2 = spikes[spikes['stimulus_presentation_id']==stim-2]

        spikes_table_next2 = spikes_bins_table(info_unit_spike_next2,time_bins,unit_IDs)
        spikes_table_next = spikes_bins_table(info_unit_spike_next,time_bins,unit_IDs)
        spikes_table_current = spikes_bins_table(info_unit_spike_current,time_bins,unit_IDs)
        spikes_table_previous = spikes_bins_table(info_unit_spike_previous,time_bins,unit_IDs)
        spikes_table_previous2 = spikes_bins_table(info_unit_spike_previous2,time_bins,unit_IDs)
        
        spikes_table_all = pd.concat([spikes_table_previous2,spikes_table_previous, spikes_table_current, spikes_table_next,spikes_table_next2], axis=1)

        data.append(spikes_table_all.values.tolist())


    Data = np.array(data)

    return Data , Train_outputs , Test_outputs


def preparing_raw_data_extended_version_whole_data(pos):
    K_test = 10
    K_train = 35

    list_of_stim_same_pos = list(grouped_by_Position.get_group(pos))
    if pos == stim1:
        list_of_stim_same_pos.remove(1)
        list_of_stim_same_pos.append(list_of_stim_same_pos[0])
        Test_outputs = [pos]*(K_test)
        Train_outputs = [pos]*(K_train)
        
    elif pos == stim2:
        list_of_stim_same_pos.remove(3645)
        list_of_stim_same_pos.append(list_of_stim_same_pos[0])
        Test_outputs = [pos]*(K_test)
        Train_outputs = [pos]*(K_train)
        
    else:
        Test_outputs = [pos]*K_test
        Train_outputs = [pos]*K_train

    data = [] #np.zeros((len(list_of_stim_same_pos),1))

    
    indx_lower_bound = int(lower_bound/bin_)
    indx_upper_bound = int(upper_bound/bin_)


    for stim in list_of_stim_same_pos:
        # Now I should assign 1 to units which in a specific time bin have spiked 
        

        info_unit_spike_next = spikes[spikes['stimulus_presentation_id']==stim+1]
        info_unit_spike_current = spikes[spikes['stimulus_presentation_id']==stim]
        info_unit_spike_previous = spikes[spikes['stimulus_presentation_id']==stim-1]


        spikes_table_next = spikes_bins_table(info_unit_spike_next,time_bins,unit_IDs)
        spikes_table_current = spikes_bins_table(info_unit_spike_current,time_bins,unit_IDs)
        spikes_table_previous = spikes_bins_table(info_unit_spike_previous,time_bins,unit_IDs)

        
        spikes_table_all = pd.concat([spikes_table_previous, spikes_table_current, spikes_table_next], axis=1)

        data.append(spikes_table_all.values.tolist())


    Data = np.array(data)

    return Data , Train_outputs , Test_outputs
    

################################################################################################################
#Parameters
D = 1000
sample_size = 10
eta_center = 0.01
eta_region = 0.001

L_spike = np.random.choice([-1, 1], size=D)
L_not_spike = (-1)*L_spike
###############################################################################################################################################
############################################################################################ for cluster
print("Arguments passed to the script:", sys.argv)

# Get the job array index
session_id = int(sys.argv[1])
br = sys.argv[2]
directory_name = sys.argv[3]
# iteration_ID = int(sys.argv[4])


############################################################################################
parts = directory_name.split("_")
start_point = (int(parts[2]),int(parts[3]))

List_of_positions = []
for i in range(3):
    for j in range(3):
        List_of_positions.append((start_point[0]+i*3,start_point[1]+j*3))

print('List_of_positions',List_of_positions)
encode_pos , decode_pos = encode_decode_position(List_of_positions)

############################################################################################

print(f"Processing brain region: {br}")

random_seed = 100 
np.random.seed(random_seed)

# Define the base path and create directories
Path = BIGDATA + '/Optimization_problem/'  # Define your base path

Path = os.path.join(Path,'Split_Merge')
os.makedirs(Path, exist_ok=True)

Path = os.path.join(Path,'Gabors')
os.makedirs(Path, exist_ok=True)

Path = os.path.join(Path,str(session_id))
os.makedirs(Path, exist_ok=True)

path_br = os.path.join(Path, br)
os.makedirs(path_br, exist_ok=True)


path_Initial_Data = os.path.join(path_br, directory_name)
os.makedirs(path_Initial_Data, exist_ok=True)


# Fix for the Aug 2026 array-job failure storm: many array tasks were
# concurrently hitting AllenSDK's lazy call_caching() on the shared
# ecephys_cache_dir/units.csv (~50MB, one file for ALL sessions). A read
# hiccup (e.g. transient NFS contention under ~50+ simultaneous opens) makes
# call_caching() treat the cache as missing and fall back to re-fetching +
# rewriting that same shared file; with multiple tasks doing this at once,
# readers see a half-written/corrupted file ("Index id invalid" /
# FileNotFoundError, see error_27859063_0.log). Serializing just this
# metadata-loading section (through unit_IDs below) with a file lock so only
# one task can be inside AllenSDK's cache-fetch path at a time fixes it,
# while leaving the expensive per-position Pool(32) extraction below
# unlocked so tasks still run in parallel for the actual work.
_CACHE_LOCK_PATH = BIGDATA + '/ecephys_cache_dir/.generate_lock'
os.makedirs(os.path.dirname(_CACHE_LOCK_PATH), exist_ok=True)
_cache_lock_file = open(_CACHE_LOCK_PATH, 'w')
print('waiting for shared AllenSDK cache lock...')
fcntl.flock(_cache_lock_file, fcntl.LOCK_EX)
print('acquired shared AllenSDK cache lock')

output_dir = BIGDATA + '/ecephys_cache_dir/'
manifest_path = os.path.join(output_dir, "manifest.json")
cache = EcephysProjectCache.from_warehouse(manifest=manifest_path)

sessions = cache.get_session_table()

print('session_id',session_id)
session = cache.get_session_data(session_id)
rf_mapping = ReceptiveFieldMapping(session)  
rf_stim_table = session.stimulus_presentations[session.stimulus_presentations.stimulus_name == 'gabors']  
rf_stim_table['stimulus_presentation_id'] = rf_stim_table.index.values
rf_stim_table['Position'] = list(zip(rf_stim_table['x_position'], rf_stim_table['y_position']))
rf_stim_table['Position'] = [((rf_stim_table['Position'].iloc[i][0]+40)/10, (rf_stim_table['Position'].iloc[i][1]+40)/10) for  i in range(len(rf_stim_table['Position']))]
grouped_by_Position = rf_stim_table.groupby('Position')["stimulus_presentation_id"]
scene_presentations = session.get_stimulus_table("gabors")

# a = rf_stim_table.iloc[0].Position
# b = rf_stim_table.iloc[1].Position
# y = rf_stim_table.iloc[-2].Position
# z = rf_stim_table.iloc[-1].Position
# stim1 = (int(a[0]),int(a[1]))
# stim2 = (int(b[0]),int(b[1]))
# stim3 = (int(y[0]),int(y[1]))
# stim4 = (int(z[0]),int(z[1]))

a = rf_stim_table.iloc[0].Position
b = rf_stim_table.iloc[-1].Position
stim1 = (int(a[0]),int(a[1]))
stim2 = (int(b[0]),int(b[1]))

if br == 'HVA':   
    br_list = ['VISam', 'VISal', 'VISrl', 'VISmma','VISpm', 'VISl','VISli']

elif br == 'VISp':
    br_list = ['VISp']
    
elif br == 'LGd':
    br_list = ['LGd']
    
elif br == 'HPF':
    br_list = ['DG','CA1','CA2','CA3','SUB']
    
BR = []
for b in session.structure_acronyms:
    if b in br_list:
        BR.append(b)
        
spikes = spikes_diff_brain_region(BR)
if spikes.empty:
    print("No spike data available. Exiting.")
    sys.exit()
    
unit_IDs = list(spikes.unit_id.unique())
num_neurons = len(unit_IDs)
print('num_neurons: ',num_neurons)

fcntl.flock(_cache_lock_file, fcntl.LOCK_UN)
_cache_lock_file.close()
print('released shared AllenSDK cache lock')

bin_ = 0.001
time_bins = np.linspace(0,0.250- round(0.250-bin_*int(np.floor(0.250/bin_)),3), int(np.floor(0.250/bin_))+1)

lower_bound = 0.25
upper_bound = 0.25
lower_bound_index = 250
upper_bound_index = 250

data , Train_outputs , Test_outputs = Multiprocessing_whole_data(preparing_raw_data_extended_version_whole_data,List_of_positions)
np.savez(os.path.join(path_Initial_Data, 'Data.npz'), data=data, Train_outputs=Train_outputs, Test_outputs=Test_outputs)


