"""
Variant of generate_extended_data.py for Stage 0.5 (MultiRegion_Project plan):
extracts a single fine-grained Allen CCF sub-structure acronym (e.g. 'VISal',
'CA1') instead of only the 4 hardcoded pooled buckets (HVA/VISp/LGd/HPF).

Everything else -- position grouping, spike extraction, Data.npz output format,
output path convention (RAW_ROOT/{session}/{br}/Initial_Data_{a}_{b}_order_classes/Data.npz)
-- is unchanged from generate_extended_data.py, so downstream loading code
never needs to distinguish a pooled region from a sub-structure.

Usage (identical calling convention to generate_extended_data.py):
    python3 generate_extended_data_subregion.py <session_id> <acronym> <directory_name>
    e.g. python3 generate_extended_data_subregion.py 761418226 VISal Initial_Data_0_0_order_classes
"""
import os
import sys
import fcntl

import numpy as np
import pandas as pd
from multiprocessing import Pool
from allensdk.brain_observatory.ecephys.ecephys_project_cache import EcephysProjectCache
from allensdk.brain_observatory.ecephys.stimulus_analysis.receptive_field_mapping import ReceptiveFieldMapping
import os
BIGDATA = os.environ.get("BIGDATA", os.path.expanduser("~/bigdata"))  # data root

print('-----------Hi Toki (subregion variant)--------------')

# Same 32-acronym eligibility list as generate_extended_data.py (module docstring
# there notes it's Allen CCF structures the pipeline has been validated against).
eligible_brain_regions = ['VISp', 'VISam', 'VISal', 'VISrl', 'VISmma', 'VISpm', 'VISl', 'VISli',
                           'CA1', 'CA2', 'CA3', 'SUB', 'ProS', 'DG', 'TH', 'LP', 'LGv', 'LGd',
                           'PP', 'PIL', 'MGv', 'PO', 'Eth', 'POL', 'APN', 'ZI',
                           'VPL', 'IGL', ' SGN', 'VPN', 'LD', 'POT', 'MRN', 'MB', 'NOT', 'PPT', 'OP', 'SCig']


def spikes_bins_table(info_unit_spike, time_bins, unit_IDs):
    spikes_table = pd.DataFrame(0, columns=time_bins[:-1], index=unit_IDs)
    for t in range(len(time_bins) - 1):
        Unit_IDs_in_bin, Unit_IDs_counts = get_unitID_in_bin(time_bins[t], time_bins[t + 1], info_unit_spike)
        for u, count in Unit_IDs_counts.items():
            spikes_table.loc[u, time_bins[t]] = count
    return spikes_table


def get_unitID_in_bin(start_time, end_time, info_unit_spike):
    condition = ((info_unit_spike['time_since_stimulus_presentation_onset'] < end_time) &
                 (start_time < info_unit_spike['time_since_stimulus_presentation_onset']))
    Unit_IDs = info_unit_spike.loc[condition, 'unit_id']
    counts = Unit_IDs.value_counts()
    return Unit_IDs.values, counts.to_dict()


def spikes_diff_brain_region(brain_regions):
    spikes = pd.DataFrame()
    for br in brain_regions:
        brain_region_units = session.units[session.units["ecephys_structure_acronym"] == br]
        spikes_br = session.presentationwise_spike_times(
            stimulus_presentation_ids=scene_presentations.index.values,
            unit_ids=brain_region_units.index.values[:]
        )
        if not spikes_br.empty:
            spikes = pd.concat([spikes, spikes_br], axis=0)
    return spikes


def preparing_raw_data_extended_version_whole_data(pos):
    K_test = 10
    K_train = 35

    list_of_stim_same_pos = list(grouped_by_Position.get_group(pos))
    if pos == stim1:
        list_of_stim_same_pos.remove(1)
        list_of_stim_same_pos.append(list_of_stim_same_pos[0])
        Test_outputs = [pos] * (K_test)
        Train_outputs = [pos] * (K_train)
    elif pos == stim2:
        list_of_stim_same_pos.remove(3645)
        list_of_stim_same_pos.append(list_of_stim_same_pos[0])
        Test_outputs = [pos] * (K_test)
        Train_outputs = [pos] * (K_train)
    else:
        Test_outputs = [pos] * K_test
        Train_outputs = [pos] * K_train

    data = []
    for stim in list_of_stim_same_pos:
        info_unit_spike_next = spikes[spikes['stimulus_presentation_id'] == stim + 1]
        info_unit_spike_current = spikes[spikes['stimulus_presentation_id'] == stim]
        info_unit_spike_previous = spikes[spikes['stimulus_presentation_id'] == stim - 1]

        spikes_table_next = spikes_bins_table(info_unit_spike_next, time_bins, unit_IDs)
        spikes_table_current = spikes_bins_table(info_unit_spike_current, time_bins, unit_IDs)
        spikes_table_previous = spikes_bins_table(info_unit_spike_previous, time_bins, unit_IDs)

        spikes_table_all = pd.concat([spikes_table_previous, spikes_table_current, spikes_table_next], axis=1)
        data.append(spikes_table_all.values.tolist())

    Data = np.array(data)
    return Data, Train_outputs, Test_outputs


def Multiprocessing_whole_data(func_name, input_):
    with Pool(32) as p:
        Data, Train_outputs, Test_outputs = [], [], []
        results = p.imap(func_name, input_)
        for data, train_outputs, test_outputs in results:
            Data.append(data)
            Train_outputs.append(train_outputs)
            Test_outputs.append(test_outputs)
    return np.array(Data), np.array(Train_outputs), np.array(Test_outputs)


print("Arguments passed to the script:", sys.argv)
session_id = int(sys.argv[1])
br = sys.argv[2]              # a single fine-grained acronym, e.g. 'VISal' -- NOT one of HVA/VISp/LGd/HPF
directory_name = sys.argv[3]

if br not in eligible_brain_regions:
    raise ValueError(f"'{br}' is not in eligible_brain_regions -- this script extracts ONE fine-grained "
                      f"sub-structure per call (unlike generate_extended_data.py's pooled HVA/HPF buckets); "
                      f"pass a single acronym from eligible_brain_regions, e.g. VISal, CA1.")
br_list = [br]

parts = directory_name.split("_")
start_point = (int(parts[2]), int(parts[3]))
List_of_positions = []
for i in range(3):
    for j in range(3):
        List_of_positions.append((start_point[0] + i * 3, start_point[1] + j * 3))
print('List_of_positions', List_of_positions)

print(f"Processing sub-structure: {br}")
random_seed = 100
np.random.seed(random_seed)

Path = BIGDATA + '/Optimization_problem/'
Path = os.path.join(Path, 'Split_Merge')
os.makedirs(Path, exist_ok=True)
Path = os.path.join(Path, 'Gabors')
os.makedirs(Path, exist_ok=True)
Path = os.path.join(Path, str(session_id))
os.makedirs(Path, exist_ok=True)
path_br = os.path.join(Path, br)
os.makedirs(path_br, exist_ok=True)
path_Initial_Data = os.path.join(path_br, directory_name)
os.makedirs(path_Initial_Data, exist_ok=True)

# Same shared-cache-lock fix as generate_extended_data.py (see that file's
# comment on the Aug 2026 array-job failure storm) -- multiple sub-structure
# extraction jobs for the same session will also hit this shared AllenSDK
# units.csv cache concurrently.
_CACHE_LOCK_PATH = BIGDATA + '/ecephys_cache_dir/.generate_lock'
os.makedirs(os.path.dirname(_CACHE_LOCK_PATH), exist_ok=True)
_cache_lock_file = open(_CACHE_LOCK_PATH, 'w')
print('waiting for shared AllenSDK cache lock...')
fcntl.flock(_cache_lock_file, fcntl.LOCK_EX)
print('acquired shared AllenSDK cache lock')

output_dir = BIGDATA + '/ecephys_cache_dir/'
manifest_path = os.path.join(output_dir, "manifest.json")
cache = EcephysProjectCache.from_warehouse(manifest=manifest_path)

print('session_id', session_id)
session = cache.get_session_data(session_id)
rf_mapping = ReceptiveFieldMapping(session)
rf_stim_table = session.stimulus_presentations[session.stimulus_presentations.stimulus_name == 'gabors']
rf_stim_table['stimulus_presentation_id'] = rf_stim_table.index.values
rf_stim_table['Position'] = list(zip(rf_stim_table['x_position'], rf_stim_table['y_position']))
rf_stim_table['Position'] = [((rf_stim_table['Position'].iloc[i][0] + 40) / 10, (rf_stim_table['Position'].iloc[i][1] + 40) / 10) for i in range(len(rf_stim_table['Position']))]
grouped_by_Position = rf_stim_table.groupby('Position')["stimulus_presentation_id"]
scene_presentations = session.get_stimulus_table("gabors")

a = rf_stim_table.iloc[0].Position
b = rf_stim_table.iloc[-1].Position
stim1 = (int(a[0]), int(a[1]))
stim2 = (int(b[0]), int(b[1]))

BR = []
for s in session.structure_acronyms:
    if s in br_list:
        BR.append(s)
print(f"structures matched in this session for '{br}': {BR}")

spikes = spikes_diff_brain_region(BR)
if spikes.empty:
    print(f"No spike data available for {br} in session {session_id}. Exiting (no Data.npz written).")
    fcntl.flock(_cache_lock_file, fcntl.LOCK_UN)
    _cache_lock_file.close()
    sys.exit()

unit_IDs = list(spikes.unit_id.unique())
num_neurons = len(unit_IDs)
print('num_neurons: ', num_neurons)

fcntl.flock(_cache_lock_file, fcntl.LOCK_UN)
_cache_lock_file.close()
print('released shared AllenSDK cache lock')

bin_ = 0.001
time_bins = np.linspace(0, 0.250 - round(0.250 - bin_ * int(np.floor(0.250 / bin_)), 3), int(np.floor(0.250 / bin_)) + 1)

data, Train_outputs, Test_outputs = Multiprocessing_whole_data(preparing_raw_data_extended_version_whole_data, List_of_positions)
np.savez(os.path.join(path_Initial_Data, 'Data.npz'), data=data, Train_outputs=Train_outputs, Test_outputs=Test_outputs)
print(f"wrote {os.path.join(path_Initial_Data, 'Data.npz')}  n_neurons={num_neurons}")
