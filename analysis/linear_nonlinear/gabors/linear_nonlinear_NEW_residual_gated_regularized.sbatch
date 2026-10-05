#!/bin/bash

#SBATCH --job-name=brain_region_processing
#SBATCH --output=logs/output_%A_%a.log
#SBATCH --error=logs/error_%A_%a.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=10G
#SBATCH --time=09:00:00
#SBATCH --partition=epyc
#SBATCH --array=0-50
#SBATCH --mail-user=YOUR_EMAIL
#SBATCH --mail-type=ALL

# Load the virtual environment
source $HOME/my_env/bin/activate
export PYTHONNOUSERSITE=True
export PYTHONPATH=$HOME/my_env/lib/python3.9/site-packages

# User inputs
session_id="$1"         # e.g., 763673393
BR="$2"               # 'Right' or 'Left'
bin_size="$3"
#current_directory="$4"
lambda="$4"
total_iterations=100
directory_index=0
iteration_index=$(( (SLURM_ARRAY_TASK_ID - 1) % total_iterations + 1 ))

# Run the script
python3 linear_nonlinear_NEW_residual_gated_regularized.py \
    "$session_id" "$BR" "$bin_size" "$lambda" "$iteration_index"

