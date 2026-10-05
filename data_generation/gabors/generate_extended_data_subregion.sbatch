#!/bin/bash

#SBATCH --job-name=subregion_pilot
#SBATCH --output=logs/subregion_%A_%a.log
#SBATCH --error=logs/subregion_%A_%a.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=12G
#SBATCH --time=01:00:00
#SBATCH --partition=short
#SBATCH --array=1-189

# Reads line SLURM_ARRAY_TASK_ID of subregion_pilot_tasks.txt (1-indexed, matching
# SLURM array convention): "session_id substructure_acronym directory_name" per line.
source $HOME/my_env/bin/activate
export PYTHONNOUSERSITE=True
export PYTHONPATH=$HOME/my_env/lib/python3.9/site-packages

TASK_LINE=$(sed -n "${SLURM_ARRAY_TASK_ID}p" subregion_pilot_tasks.txt)
read -r SESSION_ID SUBSTRUCTURE DIRNAME <<< "$TASK_LINE"

echo "task $SLURM_ARRAY_TASK_ID -> session=$SESSION_ID substructure=$SUBSTRUCTURE dir=$DIRNAME"

python3 -u generate_extended_data_subregion.py "$SESSION_ID" "$SUBSTRUCTURE" "$DIRNAME"
