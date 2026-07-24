#!/bin/bash

#SBATCH --job-name=brain_region_processing
#SBATCH --output=../../bigdata/Optimization_problem/log_files/output_%A_%a.log
#SBATCH --error=../../bigdata/Optimization_problem/log_files/error_%A_%a.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=5G
#SBATCH --time=02:00:00
#SBATCH --partition=short
#SBATCH --array=250-500
#SBATCH --mail-user=toktam.sameie1999@gmail.com
#SBATCH --mail-type=ALL

# Load the virtual environment
source /rhome/tsami002/my_env/bin/activate
export PYTHONNOUSERSITE=True
export PYTHONPATH=/rhome/tsami002/my_env/lib/python3.9/site-packages

# User inputs
session_id="$1"
BR="$2"
WC="$SLURM_ARRAY_TASK_ID"
current_directory="$3"
python3 -u  Signal_Noise_Correlation_Changing_Window_Size.py \
    "$session_id" "$BR" "$current_directory" "$WC"
