#!/bin/bash

#SBATCH --job-name=SPLIT_MERGE_GPU
#SBATCH --output=logs/output_%A_%a.log
#SBATCH --error=logs/error_%A_%a.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=20G
#SBATCH --time=02:00:00
#SBATCH --partition=short_gpu              # switch to a GPU partition
#SBATCH --gres=gpu:1                 # request 4 GPUs
#SBATCH --array=0-50
#SBATCH --mail-user=YOUR_EMAIL
#SBATCH --mail-type=ALL

# Load CUDA
module load cuda/12.1

# Activate your Python environment
source $HOME/my_env/bin/activate

# Avoid mixing user-site packages
export PYTHONNOUSERSITE=True

# Do NOT manually set PYTHONPATH unless absolutely necessary
# export PYTHONPATH=$HOME/my_env/lib/python3.9/site-packages

# Align threading to CPUs-per-task
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK

echo "CUDA_VISIBLE_DEVICES = $CUDA_VISIBLE_DEVICES"
echo "Python used:"
which python

echo "Checking torch:"
python - <<'PY'
import torch
print("torch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
PY

# User inputs
session_id="$1"         # e.g., 763673393
BR="$2"               # 'Right' or 'Left'
current_directory="$3"
total_iterations=100
directory_index=0
iteration_index=$(( (SLURM_ARRAY_TASK_ID - 1) % total_iterations + 1 ))

# Run the script
python3 -u  integration_split_gpu.py \
    "$session_id" "$BR" "$current_directory" "$iteration_index"


