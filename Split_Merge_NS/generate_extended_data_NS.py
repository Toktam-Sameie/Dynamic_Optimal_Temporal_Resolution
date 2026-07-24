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
def Wilcoxon_signed_rank(X,Y,alternative):
    res = wilcoxon(X,Y,alternative=alternative)
#     print('pvalue',res.pvalue)
    return res.pvalue

def encode_decode_position(List_of_positions):
    encode_pos = {}
    decode_pos = {}
    counter = 0 
    for pos in List_of_positions:
        encode_pos[pos] = counter
        decode_pos[counter] = pos
        counter +=1
    return encode_pos , decode_pos


################################################################################################################
def spikes_bins_table(info_unit_spike,time_bins,unit_IDs):
    
    spikes_table = pd.DataFrame(0,columns=time_bins[:-1], index=unit_IDs)
    for t in range(len(time_bins)-1):
        
        Unit_IDs_in_bin , Unit_IDs_counts = get_unitID_in_bin(time_bins[t],time_bins[t+1],info_unit_spike)
        for u, count in Unit_IDs_counts.items(): 
            spikes_table.loc[u, time_bins[t]] = count
        
    return spikes_table

def get_unitID_in_bin(start_time,end_time,info_unit_spike):
    condition = ((info_unit_spike['time_since_stimulus_presentation_onset'] < end_time) &( start_time< info_unit_spike['time_since_stimulus_presentation_onset']))
    Unit_IDs = info_unit_spike.loc[condition,'unit_id']
    counts = Unit_IDs.value_counts()
    repeated_unit_ids = np.repeat(counts.index, counts.values)
    # Unit_IDs dataframe contains unit_IDs of neurons which had spikes in this interval. 
    return Unit_IDs.values , counts.to_dict()
    
def preparing_raw_data_extended_version_whole_data(pos):
    K_test = 10
    K_train = 40

    list_of_stim_same_pos = list(grouped_by_Frame.get_group(pos))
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
    return np.array(Data) , np.array(Train_outputs) , np.array(Test_outputs)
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
# directory_name_or = 'Initial_Data_group_0_classes'
parts = directory_name.split("_")
ci = int(parts[3])
List_of_Frames = []
for ni in range(11):
    List_of_Frames.append(10*ni + ci)
    
print('List_of_Frames',List_of_Frames)
# encode_pos , decode_pos = encode_decode_position(List_of_positions)

############################################################################################

print(f"Processing brain region: {br}")

random_seed = 100 
np.random.seed(random_seed)

# Define the base path and create directories
Path = '../../bigdata/Optimization_problem/'  # Define your base path

Path = os.path.join(Path,'Split_Merge')
os.makedirs(Path, exist_ok=True)

Path = os.path.join(Path,'natural_scenes')
os.makedirs(Path, exist_ok=True)

Path = os.path.join(Path,str(session_id))
os.makedirs(Path, exist_ok=True)

path_br = os.path.join(Path, br)
os.makedirs(path_br, exist_ok=True)


path_Initial_Data = os.path.join(path_br, directory_name)
os.makedirs(path_Initial_Data, exist_ok=True)


output_dir = '../../bigdata/ecephys_cache_dir/'
manifest_path = os.path.join(output_dir, "manifest.json")
cache = EcephysProjectCache.from_warehouse(manifest=manifest_path)

sessions = cache.get_session_table()

print('session_id',session_id)
session = cache.get_session_data(session_id)
rf_mapping = ReceptiveFieldMapping(session)  
rf_stim_table = session.stimulus_presentations[session.stimulus_presentations.stimulus_name == 'natural_scenes']  
rf_stim_table['stimulus_presentation_id'] = rf_stim_table.index.values
grouped_by_Frame = rf_stim_table.groupby('frame')["stimulus_presentation_id"]
scene_presentations = session.get_stimulus_table("natural_scenes")

stim1 = rf_stim_table.iloc[0].frame
stim2 = rf_stim_table.iloc[-1].frame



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

bin_ = 0.001
time_bins = np.linspace(0,0.250- round(0.250-bin_*int(np.floor(0.250/bin_)),3), int(np.floor(0.250/bin_))+1)

lower_bound = 0.25
upper_bound = 0.25
lower_bound_index = 250
upper_bound_index = 250

data , Train_outputs , Test_outputs = Multiprocessing_whole_data(preparing_raw_data_extended_version_whole_data,List_of_Frames)
np.savez(os.path.join(path_Initial_Data, 'Data.npz'), data=data, Train_outputs=Train_outputs, Test_outputs=Test_outputs)


