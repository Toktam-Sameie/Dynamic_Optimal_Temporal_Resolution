#!/bin/bash

#SBATCH --job-name=LN_DG
#SBATCH --output=logs/DG_LN_output_%A_%a.log
#SBATCH --error=logs/DG_LN_error_%A_%a.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=10G
#SBATCH --time=06:00:00
#SBATCH --partition=epyc
#SBATCH --array=0-25
#SBATCH --mail-user=YOUR_EMAIL
#SBATCH --mail-type=ALL
# --------------------------------------------------
# Load environment
# --------------------------------------------------
source $HOME/my_env/bin/activate
export PYTHONNOUSERSITE=True
export PYTHONPATH=$HOME/my_env/lib/python3.9/site-packages
# --------------------------------------------------
# User inputs
# --------------------------------------------------
session_id="$1"          # e.g. 757216464
BR="$2"                  # e.g. VISp, LGd, HPF, etc.
directory_name="$3"      # e.g. Initial_Data_class_{class_id}
class_arg="$4"           # use "all", "0", or "1"
bin_size="$5"            # e.g. 10
total_iterations=25
# SLURM_ARRAY_TASK_ID starts from 1 if you submit --array=1-100
iteration_id=$(( (SLURM_ARRAY_TASK_ID - 1) % total_iterations + 1 ))
# --------------------------------------------------
# Run linear-nonlinear drifting gratings analysis
# --------------------------------------------------
python3 -u linear_nonlinear_lambda_grid_drifting_gratings_correct_U.py \
    "$session_id" \
    "$BR" \
    "$directory_name" \
    "$class_arg" \
    "$bin_size" \
    "$iteration_id"
