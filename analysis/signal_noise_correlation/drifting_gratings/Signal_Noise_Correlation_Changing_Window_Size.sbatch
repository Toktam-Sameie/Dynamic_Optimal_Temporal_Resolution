#!/bin/bash

#SBATCH --job-name=brain_region_processing
#SBATCH --output=logs/output_%A_%a.log
#SBATCH --error=logs/error_%A_%a.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=5G
#SBATCH --time=02:00:00
#SBATCH --partition=short
#SBATCH --array=250-600
#SBATCH --mail-user=YOUR_EMAIL
#SBATCH --mail-type=ALL

# Load the virtual environment
source $HOME/my_env/bin/activate
export PYTHONNOUSERSITE=True
export PYTHONPATH=$HOME/my_env/lib/python3.9/site-packages

# User inputs
session_id="$1"
BR="$2"
freq="$3"
WC="$SLURM_ARRAY_TASK_ID"
current_directory="$4"
python3 -u  Signal_Noise_Correlation_Changing_Window_Size.py \
    "$session_id" "$BR" "$freq" "$current_directory" "$WC"
