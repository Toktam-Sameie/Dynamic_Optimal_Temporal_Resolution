#!/bin/bash

#SBATCH --job-name=brain_region_processing
#SBATCH --output=../../bigdata/Optimization_problem/log_files/output_%A_%a.log
#SBATCH --error=../../bigdata/Optimization_problem/log_files/error_%A_%a.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=3G
#SBATCH --time=02:00:00
#SBATCH --partition=short
#SBATCH --array=0-25
#SBATCH --mail-user=toktam.sameie1999@gmail.com
#SBATCH --mail-type=ALL

# Load the virtual environment
source /rhome/tsami002/my_env/bin/activate
export PYTHONNOUSERSITE=True
export PYTHONPATH=/rhome/tsami002/my_env/lib/python3.9/site-packages

# User inputs
session_id="$1"     
BR="$2"              
current_directory="$3"
window_size="$4"
# Run the script
total_iterations=25
directory_index=0
iteration_index=$(( (SLURM_ARRAY_TASK_ID - 1) % total_iterations + 1 ))
python3 -u  Decodability.py \
    "$session_id" "$BR" "$current_directory" "$window_size" "$iteration_index"
