"""
Generate fixed-neuron drifting-gratings datasets from Allen Neuropixels data.

This cleaned generator creates extended trials around each drifting-grating onset:

    -250 ms before onset  to  +500 ms after onset

At 1 ms binning, each trial has 750 time bins:

    previous presentation: last 250 ms before current onset
    current presentation:  first 500 ms after current onset

Only the global first drifting-gratings stimulus in the whole experiment is
edge-corrected, matching the natural-scenes code logic. If that global first
stimulus belongs to the current orientation/frequency group, it is removed
because the pre-onset segment depends on stim_id - 1. Then the last valid
stimulus from the same group is duplicated so the number of trials stays
equal. Other orientation/frequency groups are not changed.

For each Allen session and requested brain-region group, it:

1. Collects all neurons in the requested region/group.
2. Randomly shuffles neurons without replacement using a deterministic seed.
3. Splits neurons into non-overlapping generated sessions of 50 neurons each.
4. For each generated session, saves Data.npz for:
      - temporal frequencies: 1, 2, 4, 8, 15 Hz
      - 2 orientation classes:
            class_0 = [0, 45, 90, 135]
            class_1 = [180, 225, 270, 315]

Output data shape:
    n_orientations x n_trials x 50_neurons x 750_time_bins

Usage:
    python generate_drifting_gratings_fixed_neurons_extended_equal_trials_global_edge.py <session_id> <BR>

Examples:
    python generate_drifting_gratings_fixed_neurons_extended_equal_trials_global_edge.py 757216464 VISp
    python generate_drifting_gratings_fixed_neurons_extended_equal_trials_global_edge.py 757216464 HVA
    python generate_drifting_gratings_fixed_neurons_extended_equal_trials_global_edge.py 757216464 HPF
    python generate_drifting_gratings_fixed_neurons_extended_equal_trials_global_edge.py 757216464 LGd
"""

import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from allensdk.brain_observatory.ecephys.ecephys_project_cache import EcephysProjectCache
import warnings
import os
BIGDATA = os.environ.get("BIGDATA", os.path.expanduser("~/bigdata"))  # data root
warnings.filterwarnings("ignore")

# =============================================================================
# User parameters
# =============================================================================
NEURONS_PER_GENERATED_SESSION = 50
N_PROCESSES = 32
BIN_SIZE = 0.001  # 1 ms

PRE_ONSET = 0.250   # seconds before current onset
POST_ONSET = 0.500  # seconds after current onset
PRESENTATION_DURATION = 2.000  # drifting gratings are 2 s in Allen Neuropixels

LIST_OF_FREQUENCIES = [1, 2, 4, 8, 15]
DICT_CLASS = {
    "class_0": [0, 45, 90, 135],
    "class_1": [180, 225, 270, 315],
}

BASE_SAVE_PATH = BIGDATA + "/Optimization_problem/drifting_gratings_fixed_neurons/"
CACHE_DIR = BIGDATA + "/ecephys_cache_dir/"


# These globals are set inside main() and used by multiprocessing workers.
spikes = None
unit_IDs = None
current_grouped_by_orientation = None
pre_time_bins = None
post_time_bins = None
global_first_stimulus_id = None


# =============================================================================
# Brain-region helpers
# =============================================================================
def get_region_list(br_name):
    """Map user-facing brain-region group names to Allen acronyms."""
    if br_name in ["All_Visuals", "HVA"]:
        return ["VISam", "VISal", "VISrl", "VISmma", "VISpm", "VISl", "VISli"]
    if br_name == "VISp":
        return ["VISp"]
    if br_name in ["hippocampal", "HPF"]:
        return ["DG", "CA1", "CA2", "CA3", "SUB"]
    if br_name in ["Thalamus", "LGd"]:
        return ["LGd"]

    raise ValueError(
        f"Unknown BR={br_name}. Use one of: HVA/All_Visuals, VISp, "
        "HPF/hippocampal, LGd/Thalamus."
    )


def get_available_region_acronyms(session, requested_regions):
    """Keep only requested acronyms that are present in this session."""
    return [region for region in session.structure_acronyms if region in requested_regions]


def get_spikes_for_regions(session, stimulus_presentations, region_acronyms):
    """Collect presentation-wise spike times for all requested brain regions."""
    all_spikes = []

    for region in region_acronyms:
        region_units = session.units[
            session.units["ecephys_structure_acronym"] == region
        ]

        if len(region_units) == 0:
            continue

        region_spikes = session.presentationwise_spike_times(
            stimulus_presentation_ids=stimulus_presentations.index.values,
            unit_ids=region_units.index.values,
        )

        if not region_spikes.empty:
            all_spikes.append(region_spikes)

    if len(all_spikes) == 0:
        return pd.DataFrame()

    return pd.concat(all_spikes, axis=0)


# =============================================================================
# Spike binning helpers
# =============================================================================
def get_unit_counts_in_bin(info_unit_spike, start_time, end_time):
    """Return spike counts per unit within one time bin."""
    condition = (
        (info_unit_spike["time_since_stimulus_presentation_onset"] < end_time)
        & (start_time <= info_unit_spike["time_since_stimulus_presentation_onset"])
    )
    return info_unit_spike.loc[condition, "unit_id"].value_counts().to_dict()


def spikes_bins_table(info_unit_spike, bins, selected_unit_ids):
    """Create neurons x time-bins spike-count table for one stimulus presentation."""
    spike_table = pd.DataFrame(0, columns=bins[:-1], index=selected_unit_ids)

    for t in range(len(bins) - 1):
        counts = get_unit_counts_in_bin(info_unit_spike, bins[t], bins[t + 1])
        for unit_id, count in counts.items():
            if unit_id in spike_table.index:
                spike_table.loc[unit_id, bins[t]] = count

    return spike_table


def build_extended_trial(stim_id):
    """
    Build one trial from -250 ms to +500 ms around current stimulus onset.

    Because presentationwise_spike_times are indexed relative to each stimulus
    presentation, the pre-onset segment is taken from the last 250 ms of the
    previous presentation, and the post-onset segment is taken from the first
    500 ms of the current presentation.
    """
    global spikes, unit_IDs, pre_time_bins, post_time_bins

    previous_stim_id = stim_id - 1

    pre_spikes = spikes[spikes["stimulus_presentation_id"] == previous_stim_id]
    post_spikes = spikes[spikes["stimulus_presentation_id"] == stim_id]

    pre_table = spikes_bins_table(pre_spikes, pre_time_bins, unit_IDs)
    post_table = spikes_bins_table(post_spikes, post_time_bins, unit_IDs)

    extended_table = pd.concat([pre_table, post_table], axis=1)
    if extended_table.shape != (len(unit_IDs), 750):
        raise RuntimeError(
            f"Bad trial shape for stim_id={stim_id}: {extended_table.shape}"
        )

    return extended_table.to_numpy(dtype=np.float32)


def prepare_orientation_data(orientation):
    """
    Build data for one orientation.

    The extended trial needs stim_id - 1 for the -250 ms pre-onset segment.
    To match the natural-scenes edge handling, only the global first stimulus
    of the whole drifting-gratings experiment is removed. If that stimulus is
    in this orientation/frequency group, duplicate the last valid stimulus
    from the same group so the number of trials remains unchanged.

    Output shape for this orientation:
        trials x neurons x 750 time bins
    """
    global current_grouped_by_orientation, global_first_stimulus_id

    K_test = 5
    K_train = 10

    stim_ids = sorted(list(current_grouped_by_orientation.get_group(orientation)))

    if global_first_stimulus_id in stim_ids:
        if len(stim_ids) < 2:
            raise RuntimeError(
                f"Orientation {orientation} only contains the global first stimulus, "
                "so it cannot be edge-corrected."
            )

        # Natural-scenes-style edge correction:
        # remove only the first stimulus of the total experiment, then append
        # a valid stimulus from the same orientation/frequency group.
        stim_ids.remove(global_first_stimulus_id)
        stim_ids.append(stim_ids[-1])

    data = []
    for stim_id in stim_ids:
        data.append(build_extended_trial(stim_id))

    train_outputs = [orientation] * K_train
    test_outputs = [orientation] * K_test

    return np.stack(data, axis=0), train_outputs, test_outputs


def multiprocessing_whole_data(func_name, inputs, n_processes=N_PROCESSES):
    """Run orientation-wise data generation in parallel."""
    with Pool(n_processes) as pool:
        data_all = []
        train_outputs_all = []
        test_outputs_all = []

        for data, train_outputs, test_outputs in pool.imap(func_name, inputs):
            data_all.append(data)
            train_outputs_all.extend(train_outputs)
            test_outputs_all.extend(test_outputs)

    return (
        np.array(data_all),
        np.array(train_outputs_all),
        np.array(test_outputs_all),
    )


# =============================================================================
# Main
# =============================================================================
def main():
    global spikes, unit_IDs, current_grouped_by_orientation, pre_time_bins, post_time_bins, global_first_stimulus_id

    if len(sys.argv) < 3:
        raise ValueError(
            "Usage: python generate_drifting_gratings_fixed_neurons_extended_equal_trials_global_edge.py "
            "<session_id> <BR>"
        )

    session_id = int(sys.argv[1])
    BR = sys.argv[2]

    print("-----------Hi Toki--------------")
    print("session_id:", session_id)
    print("BR:", BR)
    print("trial window: -250 ms to +500 ms around onset")

    requested_regions = get_region_list(BR)

    manifest_path = os.path.join(CACHE_DIR, "manifest.json")
    cache = EcephysProjectCache.from_warehouse(manifest=manifest_path)
    session = cache.get_session_data(session_id)

    dg_stim_table = session.stimulus_presentations[
        session.stimulus_presentations.stimulus_name == "drifting_gratings"
    ].copy()
    dg_stim_table["stimulus_presentation_id"] = dg_stim_table.index.values

    # Remove invalid temporal-frequency rows.
    dg_stim_table = dg_stim_table[dg_stim_table["temporal_frequency"] != "null"].copy()
    #dg_stim_table = dg_stim_table.sort_values("stimulus_presentation_id")
    dg_stim_table["stimulus_presentation_id"] = dg_stim_table.index.to_numpy()
    # Only this global first drifting-gratings stimulus is edge-corrected,
    # exactly like the natural-scenes code handled only the total experiment edge.
    global_first_stimulus_id = int(dg_stim_table["stimulus_presentation_id"].iloc[0])
    print("global_first_stimulus_id removed only if present in a group:", global_first_stimulus_id)

    scene_presentations = session.get_stimulus_table("drifting_gratings")

    available_regions = get_available_region_acronyms(session, requested_regions)
    print("available regions:", available_regions)

    full_spikes = get_spikes_for_regions(
        session=session,
        stimulus_presentations=scene_presentations,
        region_acronyms=available_regions,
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
            f"Skipping session {session_id}, BR {BR}: only {num_neurons} neurons, "
            f"but {NEURONS_PER_GENERATED_SESSION} are required."
        )
        sys.exit(0)

    # Deterministic random non-overlapping 50-neuron generated sessions.
    RANDOM_SEED = int(str(session_id)[-4:])
    rng = np.random.default_rng(RANDOM_SEED)
    shuffled_unit_IDs = rng.choice(
        full_unit_IDs,
        size=num_generated_sessions * NEURONS_PER_GENERATED_SESSION,
        replace=False,
    )

    # Last 250 ms of previous presentation and first 500 ms of current presentation.
    pre_time_bins = np.linspace(
        PRESENTATION_DURATION - PRE_ONSET,
        PRESENTATION_DURATION,
        int(PRE_ONSET / BIN_SIZE) + 1,
    )
    post_time_bins = np.linspace(
        0.0,
        POST_ONSET,
        int(POST_ONSET / BIN_SIZE) + 1,
    )

    expected_time_bins = int((PRE_ONSET + POST_ONSET) / BIN_SIZE)

    base_br_path = os.path.join(BASE_SAVE_PATH, BR)
    os.makedirs(base_br_path, exist_ok=True)

    for generated_session_id in range(num_generated_sessions):
        neuron_start = generated_session_id * NEURONS_PER_GENERATED_SESSION
        neuron_end = neuron_start + NEURONS_PER_GENERATED_SESSION

        unit_IDs = list(shuffled_unit_IDs[neuron_start:neuron_end])
        spikes = full_spikes[full_spikes["unit_id"].isin(unit_IDs)].copy()

        generated_session_name = str(session_id)
        if num_generated_sessions > 1:
            generated_session_name = f"{session_id}_generated_session_{generated_session_id}"

        print(
            f"\nGenerating {generated_session_name}: "
            f"neurons {neuron_start}:{neuron_end}"
        )

        generated_session_path = os.path.join(base_br_path, generated_session_name)
        os.makedirs(generated_session_path, exist_ok=True)

        window_path = os.path.join(generated_session_path, "interval_minus250_500")
        os.makedirs(window_path, exist_ok=True)

        for frequency in LIST_OF_FREQUENCIES:
            frequency_group = dg_stim_table[
                dg_stim_table["temporal_frequency"] == frequency
            ]

            if frequency_group.empty:
                print(f"Skipping missing frequency {frequency}")
                continue

            current_grouped_by_orientation = frequency_group.groupby("orientation")[
                "stimulus_presentation_id"
            ]

            frequency_path = os.path.join(window_path, f"frequency_{frequency}")
            os.makedirs(frequency_path, exist_ok=True)

            for class_id in range(2):
                directory_name = f"Initial_Data_class_{class_id}"
                list_of_orientations = DICT_CLASS[f"class_{class_id}"]

                missing_orientations = [
                    ori
                    for ori in list_of_orientations
                    if ori not in current_grouped_by_orientation.groups
                ]
                if len(missing_orientations) > 0:
                    print(
                        f"Skipping class_{class_id}, frequency {frequency}: "
                        f"missing orientations {missing_orientations}"
                    )
                    continue

                output_dir = os.path.join(frequency_path, directory_name)
                os.makedirs(output_dir, exist_ok=True)

                data, Train_outputs, Test_outputs = multiprocessing_whole_data(
                    prepare_orientation_data,
                    list_of_orientations,
                )

                if data.ndim != 4:
                    raise RuntimeError(f"Expected 4D data. Got shape: {data.shape}")

                if data.shape[-2] != NEURONS_PER_GENERATED_SESSION:
                    raise RuntimeError(
                        "Generated data does not contain exactly "
                        f"{NEURONS_PER_GENERATED_SESSION} neurons. Shape: {data.shape}"
                    )

                if data.shape[-1] != expected_time_bins:
                    raise RuntimeError(
                        f"Expected {expected_time_bins} time bins. Got shape: {data.shape}"
                    )

                output_file = os.path.join(output_dir, "Data.npz")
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
