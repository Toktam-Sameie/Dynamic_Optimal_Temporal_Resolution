import os
import sys
import numpy as np
import pandas as pd
from multiprocessing import Pool

from allensdk.brain_observatory.ecephys.ecephys_project_cache import EcephysProjectCache
import os
BIGDATA = os.environ.get("BIGDATA", os.path.expanduser("~/bigdata"))  # data root


print("-----------Hi Toki--------------")
print("Arguments passed to the script:", sys.argv)


# ============================================================
# Inputs
# ============================================================
session_id = int(sys.argv[1])
br = sys.argv[2]
directory_name = sys.argv[3]


# ============================================================
# Settings
# ============================================================
NEURONS_PER_GENERATED_SESSION = 50
N_PROCESSES = 32
BIN_SIZE = 0.001
STIM_DURATION = 0.250

BASE_SAVE_PATH = BIGDATA + "/Optimization_problem/Split_Merge/natural_scenes_fixed_neurons/"
CACHE_DIR = BIGDATA + "/ecephys_cache_dir/"


# ============================================================
# Natural-scenes class group
# Example directory_name: Initial_Data_group_0_classes
# This gives frames: ci, ci+10, ..., ci+100
# ============================================================
parts = directory_name.split("_")
ci = int(parts[3])
List_of_Frames = [10 * ni + ci for ni in range(11)]
print("List_of_Frames:", List_of_Frames)


# ============================================================
# Brain-region mapping
# ============================================================
def get_br_list(br):
    if br == "HVA":
        return ["VISam", "VISal", "VISrl", "VISmma", "VISpm", "VISl", "VISli"]
    elif br == "VISp":
        return ["VISp"]
    elif br == "LGd":
        return ["LGd"]
    elif br == "HPF":
        return ["DG", "CA1", "CA2", "CA3", "SUB"]
    else:
        return [br]


# ============================================================
# Spike binning helpers
# ============================================================
def get_unitID_in_bin(start_time, end_time, info_unit_spike):
    condition = (
        (info_unit_spike["time_since_stimulus_presentation_onset"] < end_time)
        & (start_time < info_unit_spike["time_since_stimulus_presentation_onset"])
    )
    unit_ids_in_bin = info_unit_spike.loc[condition, "unit_id"]
    counts = unit_ids_in_bin.value_counts()
    return unit_ids_in_bin.values, counts.to_dict()


def spikes_bins_table(info_unit_spike, time_bins, unit_IDs):
    spikes_table = pd.DataFrame(0, columns=time_bins[:-1], index=unit_IDs)

    for t in range(len(time_bins) - 1):
        _, unit_counts = get_unitID_in_bin(time_bins[t], time_bins[t + 1], info_unit_spike)
        for u, count in unit_counts.items():
            if u in spikes_table.index:
                spikes_table.loc[u, time_bins[t]] = count

    return spikes_table


# ============================================================
# Get spikes for selected brain-region group
# ============================================================
def spikes_diff_brain_region(session, scene_presentations, brain_regions):
    spikes_all = pd.DataFrame()

    for region in brain_regions:
        brain_region_units = session.units[
            session.units["ecephys_structure_acronym"] == region
        ]

        if brain_region_units.empty:
            continue

        spikes_region = session.presentationwise_spike_times(
            stimulus_presentation_ids=scene_presentations.index.values,
            unit_ids=brain_region_units.index.values[:],
        )

        if not spikes_region.empty:
            spikes_all = pd.concat([spikes_all, spikes_region], axis=0)

    return spikes_all


# ============================================================
# Global variables used inside multiprocessing workers
# ============================================================
spikes = None
grouped_by_Frame = None
stim1 = None
stim2 = None
unit_IDs = None
time_bins = None


# ============================================================
# Natural-scenes extended data: previous/current/next presentation
# ============================================================
def preparing_raw_data_extended_version_whole_data(pos):
    K_test = 10
    K_train = 40

    list_of_stim_same_pos = list(grouped_by_Frame.get_group(pos))

    # Edge corrections copied from the original natural-scenes code.
    if pos == stim1:
        if 1 in list_of_stim_same_pos:
            list_of_stim_same_pos.remove(1)
        list_of_stim_same_pos.append(list_of_stim_same_pos[-1])
        Test_outputs = [pos] * K_test
        Train_outputs = [pos] * K_train

    elif pos == stim2:
        if 3645 in list_of_stim_same_pos:
            list_of_stim_same_pos.remove(3645)
        list_of_stim_same_pos.append(list_of_stim_same_pos[-1])
        Test_outputs = [pos] * K_test
        Train_outputs = [pos] * K_train

    else:
        Test_outputs = [pos] * K_test
        Train_outputs = [pos] * K_train

    data = []

    for stim in list_of_stim_same_pos:
        info_unit_spike_previous = spikes[spikes["stimulus_presentation_id"] == stim - 1]
        info_unit_spike_current = spikes[spikes["stimulus_presentation_id"] == stim]
        info_unit_spike_next = spikes[spikes["stimulus_presentation_id"] == stim + 1]

        spikes_table_previous = spikes_bins_table(info_unit_spike_previous, time_bins, unit_IDs)
        spikes_table_current = spikes_bins_table(info_unit_spike_current, time_bins, unit_IDs)
        spikes_table_next = spikes_bins_table(info_unit_spike_next, time_bins, unit_IDs)

        spikes_table_all = pd.concat(
            [spikes_table_previous, spikes_table_current, spikes_table_next],
            axis=1,
        )

        data.append(spikes_table_all.values.tolist())

    Data = np.array(data)
    return Data, Train_outputs, Test_outputs


# ============================================================
# Multiprocessing wrapper
# ============================================================
def Multiprocessing_whole_data(func_name, input_):
    with Pool(N_PROCESSES) as p:
        Data = []
        Train_outputs = []
        Test_outputs = []

        results = p.imap(func_name, input_)

        for data, train_outputs, test_outputs in results:
            Data.append(data)
            Train_outputs.extend(train_outputs)
            Test_outputs.extend(test_outputs)

    return np.array(Data), np.array(Train_outputs), np.array(Test_outputs)


# ============================================================
# Main
# ============================================================
def main():
    global spikes, grouped_by_Frame, stim1, stim2, unit_IDs, time_bins

    print(f"Processing session_id={session_id}, brain region={br}")

    manifest_path = os.path.join(CACHE_DIR, "manifest.json")
    cache = EcephysProjectCache.from_warehouse(manifest=manifest_path)

    session = cache.get_session_data(session_id)

    rf_stim_table = session.stimulus_presentations[
        session.stimulus_presentations.stimulus_name == "natural_scenes"
    ].copy()
    rf_stim_table["stimulus_presentation_id"] = rf_stim_table.index.values

    grouped_by_Frame = rf_stim_table.groupby("frame")["stimulus_presentation_id"]
    scene_presentations = session.get_stimulus_table("natural_scenes")

    stim1 = rf_stim_table.iloc[0].frame
    stim2 = rf_stim_table.iloc[-1].frame

    requested_regions = get_br_list(br)
    available_regions = [r for r in session.structure_acronyms if r in requested_regions]

    full_spikes = spikes_diff_brain_region(
        session=session,
        scene_presentations=scene_presentations,
        brain_regions=available_regions,
    )

    if full_spikes.empty:
        print("No spike data available. Exiting.")
        sys.exit(0)

    full_unit_IDs = list(full_spikes.unit_id.unique())
    num_neurons = len(full_unit_IDs)
    num_generated_sessions = num_neurons // NEURONS_PER_GENERATED_SESSION

    print("num_neurons:", num_neurons)
    print("num_generated_sessions:", num_generated_sessions)

    if num_generated_sessions == 0:
        print(
            f"Skipping session {session_id}, brain region {br}, because it has "
            f"fewer than {NEURONS_PER_GENERATED_SESSION} neurons ({num_neurons})."
        )
        sys.exit(0)

    RANDOM_SEED = int(str(session_id)[-4:])
    rng = np.random.default_rng(RANDOM_SEED)

    shuffled_unit_IDs = rng.choice(
        full_unit_IDs,
        size=num_generated_sessions * NEURONS_PER_GENERATED_SESSION,
        replace=False,
    )

    time_bins = np.linspace(
        0,
        STIM_DURATION
        - round(STIM_DURATION - BIN_SIZE * int(np.floor(STIM_DURATION / BIN_SIZE)), 3),
        int(np.floor(STIM_DURATION / BIN_SIZE)) + 1,
    )

    path_br = os.path.join(BASE_SAVE_PATH, br)
    os.makedirs(path_br, exist_ok=True)

    for generated_session_id in range(num_generated_sessions):
        neuron_start = generated_session_id * NEURONS_PER_GENERATED_SESSION
        neuron_end = neuron_start + NEURONS_PER_GENERATED_SESSION

        unit_IDs = shuffled_unit_IDs[neuron_start:neuron_end]
        spikes = full_spikes[full_spikes["unit_id"].isin(unit_IDs)].copy()

        print(
            f"Generating fixed-neuron session {generated_session_id + 1}/"
            f"{num_generated_sessions} using neurons {neuron_start}:{neuron_end}"
        )

        generated_session_name = f"session_{session_id}_{generated_session_id}"

        path_session = os.path.join(path_br, generated_session_name)
        os.makedirs(path_session, exist_ok=True)

        path_Initial_Data = os.path.join(path_session, directory_name)
        os.makedirs(path_Initial_Data, exist_ok=True)

        data, Train_outputs, Test_outputs = Multiprocessing_whole_data(
            preparing_raw_data_extended_version_whole_data,
            List_of_Frames,
        )

        if data.ndim < 3 or data.shape[-2] != NEURONS_PER_GENERATED_SESSION:
            raise RuntimeError(
                "Generated data does not contain exactly "
                f"{NEURONS_PER_GENERATED_SESSION} neurons. Shape: {data.shape}"
            )

        output_file = os.path.join(path_Initial_Data, "Data.npz")
        np.savez(
            output_file,
            data=data,
            Train_outputs=Train_outputs,
            Test_outputs=Test_outputs,
        )

        print(f"Saved: {output_file}; data shape: {data.shape}")

    print("successful")


if __name__ == "__main__":
    main()
