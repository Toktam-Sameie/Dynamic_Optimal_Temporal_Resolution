#!/bin/bash

#SBATCH --job-name=LN_NS
#SBATCH --output=../../bigdata/Optimization_problem/log_files/LN_NS_output_%A_%a.log
#SBATCH --error=../../bigdata/Optimization_problem/log_files/LN_NS_error_%A_%a.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=10G
#SBATCH --time=06:00:00
#SBATCH --partition=epyc
#SBATCH --array=0-25
#SBATCH --mail-user=toktam.sameie1999@gmail.com
#SBATCH --mail-type=ALL

source /rhome/tsami002/my_env/bin/activate
export PYTHONNOUSERSITE=True
export PYTHONPATH=/rhome/tsami002/my_env/lib/python3.9/site-packages

session_id="$1"
BR="$2"
directory_template="$3"
bin_size="$4"

total_iterations=100
iteration_id=$(( (SLURM_ARRAY_TASK_ID - 1) % total_iterations + 1 ))

python3 -u linear_nonlinear_lambda_grid_NS.py \
    "$session_id" "$BR" "$directory_template" "$bin_size" "$iteration_id"
