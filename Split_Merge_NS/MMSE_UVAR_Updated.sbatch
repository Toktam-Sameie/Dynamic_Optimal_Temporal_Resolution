#!/bin/bash

#SBATCH --job-name=brain_region_processing
#SBATCH --output=../../bigdata/Optimization_problem/log_files/output_%A_%a.log
#SBATCH --error=../../bigdata/Optimization_problem/log_files/error_%A_%a.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=3G
#SBATCH --time=02:00:00
#SBATCH --partition=epyc
#SBATCH --array=0-50
#SBATCH --mail-user=toktam.sameie1999@gmail.com
#SBATCH --mail-type=ALL

# Load the virtual environment
source /rhome/tsami002/my_env/bin/activate
export PYTHONNOUSERSITE=True
export PYTHONPATH=/rhome/tsami002/my_env/lib/python3.9/site-packages

# User inputs
session_id="$1"         # e.g., 763673393
BR="$2"               # 'Right' or 'Left'
#current_directory="$3"
total_iterations=100
directory_index=0
iteration_index=$(( (SLURM_ARRAY_TASK_ID - 1) % total_iterations + 1 ))

# Run the script
python3 MMSE_UVAR_Updated.py \
    "$session_id" "$BR" "$iteration_index"

