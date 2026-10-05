#!/bin/bash

#SBATCH --job-name=brain_region_processing
#SBATCH --output=logs/output_%A_%a.log
#SBATCH --error=logs/error_%A_%a.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=3G
#SBATCH --time=02:00:00
#SBATCH --partition=short
#SBATCH --array=0-50
#SBATCH --mail-user=YOUR_EMAIL
#SBATCH --mail-type=ALL

# Load the virtual environment
source $HOME/my_env/bin/activate
export PYTHONNOUSERSITE=True
export PYTHONPATH=$HOME/my_env/lib/python3.9/site-packages

# User inputs
session_id="$1"     
BR="$2"              
#current_directory="$3"
window_size="$3"
# Run the script
C_REG="$4"
dir="$5"
total_iterations=100
directory_index=0
iteration_index=$(( (SLURM_ARRAY_TASK_ID - 1) % total_iterations + 1 ))
python3 -u  Decodability_spike_trains.py \
    "$session_id" "$BR" "$window_size" "$C_REG" "$dir" "$iteration_index"
