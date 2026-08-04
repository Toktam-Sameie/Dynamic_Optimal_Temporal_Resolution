"""
Compute 5 summary statistics of the split-merge averaged-bin-size curve
for every (region, classification-session case) in each of the 3 tasks:
Gabor, Natural Scenes, Drifting Gratings.

Statistics per case (all computed on the mean curve sliced to [250:500],
same convention used throughout the Z_Gabor / Z_Natural_Scenes /
Z_Drifting_Grating notebooks):
  1. min_value        - min of the mean bin-size curve
  2. argmin_index      - index (0..249) where the minimum occurs
  3. sem_ratio_min_max - sem_curve[argmin] / max(sem_curve)  (sem computed
                          across the split-merge iterations for that case)
  4. first_value       - mean curve value at index 0
  5. last_value        - mean curve value at index -1
"""
import os
import glob
import pickle
import numpy as np
import pandas as pd

SPLIT_MERGE_ROOT = '/media/hdd/toktam/Optimization_problem/Split_Merge/'
N_ITERATIONS = 25
SLICE = slice(250, 500)

REGIONS = ['HVA', 'VISp', 'LGd', 'HPF']
REGION_COLORS = {
    "VISp": "#009E73",
    "HVA":  "#D81B60",
    "LGd":  "#DAA520",
    "HPF":  "#795548",
}


def calculate_bin_sizes_and_assign_bin_length(array1):
    array = np.array(array1)
    bin_splitting_pattern = array[np.lexsort((array[:, 1], array[:, 0]))]
    y = []
    for i, t in enumerate(bin_splitting_pattern):
        if i == len(bin_splitting_pattern) - 1:
            length = t[1] - t[0]
            y.extend([length] * length)
        elif t[1] != bin_splitting_pattern[i + 1][0]:
            length = bin_splitting_pattern[i + 1][0] - t[0]
            y.extend([length] * length)
        else:
            length = t[1] - t[0]
            y.extend([length] * length)
    return y


def mean_sem(curves):
    curves = np.array(curves)
    mean = np.mean(curves, axis=0)
    sem = np.std(curves, axis=0) / np.sqrt(len(curves))
    return mean, sem


def load_case_curves(class_path, n_iterations=N_ITERATIONS):
    """Load the bin-size curve for every existing split_merge_iteration_i.pkl in class_path."""
    curves = []
    for i in range(n_iterations):
        path_i = os.path.join(class_path, f'split_merge_iteration_{i}.pkl')
        if os.path.exists(path_i):
            with open(path_i, "rb") as f:
                results = pickle.load(f)
            final_edges = results["final_edges"]
            data = [[final_edges[k], final_edges[k + 1]] for k in range(len(final_edges) - 1)]
            curves.append(calculate_bin_sizes_and_assign_bin_length(data))
    return curves


def compute_stats(mean_curve, sem_curve):
    imin = int(np.argmin(mean_curve))
    return {
        "min_value": float(mean_curve[imin]),
        "argmin_index": imin,
        "sem_ratio_min_max": float(sem_curve[imin] / np.max(sem_curve)),
        "first_value": float(mean_curve[0]),
        "last_value": float(mean_curve[-1]),
    }


def discover_sessions(task_base, region):
    region_dir = os.path.join(task_base, region)
    if not os.path.isdir(region_dir):
        return []
    sessions = []
    for name in sorted(os.listdir(region_dir)):
        if name.startswith('session_'):
            sessions.append(int(name.replace('session_', '')))
    return sorted(sessions)


# --------------------------------------------------------------------------
# GABOR: case = (region, session_id, class_point=(ci,cj))
# --------------------------------------------------------------------------
GABOR_BASE = os.path.join(SPLIT_MERGE_ROOT, 'Gabors_fixed_neurons_results/')
GABOR_FOLDER = {
    'HVA':  'No_StandartScaler_Mean_keep_dim_the_same_No_Penalty_warm_start_0.1',
    'VISp': 'No_StandartScaler_Mean_keep_dim_the_same_No_Penalty_warm_start',
    'LGd':  'No_StandartScaler_Mean_keep_dim_the_same_No_Penalty_warm_start',
    'HPF':  'No_StandartScaler_Mean_keep_dim_the_same_No_Penalty_warm_start',
}


def gabor_cases():
    rows = []
    for br in REGIONS:
        sessions = discover_sessions(GABOR_BASE, br)
        for session_id in sessions:
            session_dir = os.path.join(GABOR_BASE, br, f'session_{session_id}', GABOR_FOLDER[br])
            if not os.path.isdir(session_dir):
                continue
            class_dirs = sorted(d for d in os.listdir(session_dir) if d.startswith('class_'))
            for cdir in class_dirs:
                class_path = os.path.join(session_dir, cdir)
                curves = load_case_curves(class_path)
                if len(curves) == 0:
                    continue
                mean_curve, sem_curve = mean_sem(curves)
                mean_curve = mean_curve[SLICE]
                sem_curve = sem_curve[SLICE]
                if len(mean_curve) != 250:
                    continue
                stats = compute_stats(mean_curve, sem_curve)
                rows.append({
                    "task": "Gabor", "region": br, "session_id": session_id,
                    "case": cdir.replace('class_', ''), "n_iterations": len(curves),
                    **stats,
                })
    return rows


# --------------------------------------------------------------------------
# NATURAL SCENES: case = (region, session_id, class_id)
# --------------------------------------------------------------------------
NS_BASE = os.path.join(SPLIT_MERGE_ROOT, 'natural_scenes_fixed_neurons_results/')
NS_FOLDER = 'No_StandartScaler_Mean_keep_dim_the_same_No_Penalty_warm_start_0.1'


def natural_scenes_cases():
    rows = []
    for br in REGIONS:
        sessions = discover_sessions(NS_BASE, br)
        for session_id in sessions:
            session_dir = os.path.join(NS_BASE, br, f'session_{session_id}', NS_FOLDER)
            if not os.path.isdir(session_dir):
                continue
            class_dirs = sorted(d for d in os.listdir(session_dir) if d.startswith('class_'))
            for cdir in class_dirs:
                class_path = os.path.join(session_dir, cdir)
                curves = load_case_curves(class_path)
                if len(curves) == 0:
                    continue
                mean_curve, sem_curve = mean_sem(curves)
                mean_curve = mean_curve[SLICE]
                sem_curve = sem_curve[SLICE]
                if len(mean_curve) != 250:
                    continue
                stats = compute_stats(mean_curve, sem_curve)
                rows.append({
                    "task": "Natural Scenes", "region": br, "session_id": session_id,
                    "case": cdir.replace('class_', ''), "n_iterations": len(curves),
                    **stats,
                })
    return rows


# --------------------------------------------------------------------------
# DRIFTING GRATINGS: case = (region, session_id, frequency, class_id)
# --------------------------------------------------------------------------
DG_BASE = os.path.join(SPLIT_MERGE_ROOT, 'drifting_gratings_fixed_neurons_results/')
DG_FOLDER = 'No_StandartScaler_Mean_keep_dim_the_same_No_Penalty_warm_start_0.1'


def drifting_gratings_cases():
    rows = []
    for br in REGIONS:
        sessions = discover_sessions(DG_BASE, br)
        for session_id in sessions:
            freq_root = os.path.join(DG_BASE, br, f'session_{session_id}', DG_FOLDER)
            if not os.path.isdir(freq_root):
                continue
            freq_dirs = sorted(d for d in os.listdir(freq_root) if d.startswith('frequency_'))
            for fdir in freq_dirs:
                freq_path = os.path.join(freq_root, fdir)
                class_dirs = sorted(d for d in os.listdir(freq_path) if d.startswith('class_'))
                for cdir in class_dirs:
                    class_path = os.path.join(freq_path, cdir)
                    curves = load_case_curves(class_path)
                    if len(curves) == 0:
                        continue
                    mean_curve, sem_curve = mean_sem(curves)
                    mean_curve = mean_curve[SLICE]
                    sem_curve = sem_curve[SLICE]
                    if len(mean_curve) != 250:
                        continue
                    stats = compute_stats(mean_curve, sem_curve)
                    rows.append({
                        "task": "Drifting Gratings", "region": br, "session_id": session_id,
                        "case": f"{fdir.replace('frequency_', 'freq')}_{cdir.replace('class_', 'cls')}",
                        "n_iterations": len(curves),
                        **stats,
                    })
    return rows


if __name__ == "__main__":
    all_rows = []
    print("Gabor...")
    all_rows += gabor_cases()
    print(f"  {len(all_rows)} cases so far")
    print("Natural Scenes...")
    ns = natural_scenes_cases()
    all_rows += ns
    print(f"  +{len(ns)} -> {len(all_rows)} cases so far")
    print("Drifting Gratings...")
    dg = drifting_gratings_cases()
    all_rows += dg
    print(f"  +{len(dg)} -> {len(all_rows)} cases total")

    df = pd.DataFrame(all_rows)
    out_csv = "/tmp/claude-1003/-home-toktam-Analysis-Entropy-Decodability-Signal-noise-correlation/28503787-8763-42a1-9e4e-6ebe7a504ae3/scratchpad/split_merge_stats.csv"
    df.to_csv(out_csv, index=False)
    print(f"\nSaved {len(df)} rows to {out_csv}")
    print(df.groupby(['task', 'region']).size())
