import os
import sys
import numpy as np
from allensdk.brain_observatory.ecephys.ecephys_project_cache import EcephysProjectCache
import warnings
import os
BIGDATA = os.environ.get("BIGDATA", os.path.expanduser("~/bigdata"))  # data root
warnings.filterwarnings("ignore")


LIST_OF_FREQUENCIES = [1, 2, 4, 8, 15]

DICT_CLASS = {
    "class_0": [0, 45, 90, 135],
    "class_1": [180, 225, 270, 315],
}

BASE_SAVE_PATH = BIGDATA + "/Optimization_problem/Split_Merge/drifting_gratings_fixed_neurons/"
CACHE_DIR = BIGDATA + "/ecephys_cache_dir/"


def build_U_for_frequency_class(
    frequency_group,
    list_of_orientations,
    frequency,
    global_first_stimulus_id,
):
    U_all_orientations = []

    for orientation in list_of_orientations:
        stim_ids = sorted(
            list(
                frequency_group[
                    frequency_group["orientation"] == orientation
                ]["stimulus_presentation_id"]
            )
        )

        if global_first_stimulus_id in stim_ids:
            stim_ids.remove(global_first_stimulus_id)
            stim_ids.append(stim_ids[-1])

        U_ori = np.column_stack([
            np.full(len(stim_ids), frequency),
            np.full(len(stim_ids), orientation / 45.0),
        ])

        U_all_orientations.append(U_ori)

    return np.array(U_all_orientations, dtype=float)


def main():
    if len(sys.argv) < 3:
        raise ValueError(
            "Usage: python generate_drifting_gratings_U.py <session_id> <BR>"
        )

    session_id = int(sys.argv[1])
    BR = sys.argv[2]

    print("session_id:", session_id)
    print("BR:", BR)

    manifest_path = os.path.join(CACHE_DIR, "manifest.json")
    cache = EcephysProjectCache.from_warehouse(manifest=manifest_path)
    session = cache.get_session_data(session_id)

    dg_stim_table = session.stimulus_presentations[
        session.stimulus_presentations.stimulus_name == "drifting_gratings"
    ].copy()

    dg_stim_table["stimulus_presentation_id"] = dg_stim_table.index.to_numpy()

    dg_stim_table = dg_stim_table[
        dg_stim_table["temporal_frequency"] != "null"
    ].copy()

    dg_stim_table["stimulus_presentation_id"] = dg_stim_table.index.to_numpy()

    global_first_stimulus_id = int(
        dg_stim_table["stimulus_presentation_id"].iloc[0]
    )

    print("global_first_stimulus_id:", global_first_stimulus_id)

    base_br_path = os.path.join(BASE_SAVE_PATH, BR)

    base_session_path = os.path.join(
        base_br_path,
        f"session_{session_id}"
    )

    if not os.path.isdir(base_session_path):
        raise FileNotFoundError(f"Could not find {base_session_path}")

    window_path = os.path.join(
        base_session_path,
        "interval_minus250_500"
    )

    if not os.path.isdir(window_path):
        raise FileNotFoundError(f"Could not find {window_path}")

    for class_id in range(2):

        list_of_orientations = DICT_CLASS[f"class_{class_id}"]

        U_all_frequencies = []

        for frequency in LIST_OF_FREQUENCIES:

            frequency_group = dg_stim_table[
                dg_stim_table["temporal_frequency"] == frequency
            ]

            if frequency_group.empty:
                print(f"Skipping missing frequency {frequency}")
                continue

            grouped_by_orientation = frequency_group.groupby("orientation")[
                "stimulus_presentation_id"
            ]

            missing_orientations = [
                ori
                for ori in list_of_orientations
                if ori not in grouped_by_orientation.groups
            ]

            if len(missing_orientations) > 0:
                print(
                    f"Skipping class_{class_id}, frequency {frequency}: "
                    f"missing orientations {missing_orientations}"
                )
                continue

            U_freq = build_U_for_frequency_class(
                frequency_group=frequency_group,
                list_of_orientations=list_of_orientations,
                frequency=frequency,
                global_first_stimulus_id=global_first_stimulus_id,
            )

            U_all_frequencies.append(U_freq)

        U = np.concatenate(U_all_frequencies, axis=0)


        window_path_new = os.path.join(
            BASE_SAVE_PATH,
            "interval_minus250_500"
        )
        os.makedirs(window_path_new, exist_ok=True)

        save_path = os.path.join(
            window_path_new,
            f"U_class_{class_id}.npy"
        )

        np.save(save_path, U)

        print(f"Saved: {save_path}")
        print(f"U_class_{class_id} shape:", U.shape)

    print("successful")


if __name__ == "__main__":
    main()

