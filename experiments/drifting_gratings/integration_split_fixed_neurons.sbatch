#!/bin/bash

#SBATCH --job-name=brain_region_processing
#SBATCH --output=logs/output_%A_%a.log
#SBATCH --error=logs/error_%A_%a.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=7-00:00:00
#SBATCH --partition=epyc
#SBATCH --array=0-25
#SBATCH --mail-user=YOUR_EMAIL
#SBATCH --mail-type=ALL

# Load the virtual environment
source $HOME/my_env/bin/activate
export PYTHONNOUSERSITE=True
export PYTHONPATH=$HOME/my_env/lib/python3.9/site-packages

# User inputs
session_id="$1"         # e.g., 763673393
BR="$2"
freq="$3"               # 'Right' or 'Left'
current_directory="$4"
C_REG="$5"
total_iterations=25
directory_index=0
iteration_index=$(( (SLURM_ARRAY_TASK_ID - 1) % total_iterations + 1 ))

# Run the script
python3 -u  integration_split_fixed_neurons.py \
    "$session_id" "$BR" "$freq" "$current_directory" "$C_REG" "$iteration_index"

