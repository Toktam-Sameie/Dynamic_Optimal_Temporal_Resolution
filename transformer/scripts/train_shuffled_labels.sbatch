#!/bin/bash

#SBATCH --job-name=spike_transformer_shuflabels
#SBATCH --output=$HOME/bigdata/Transformer_Project/logs/output_%j.log
#SBATCH --error=$HOME/bigdata/Transformer_Project/logs/error_%j.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=24:00:00
#SBATCH --partition=epyc

# See scripts/train.sbatch for the CPU-fallback rationale and the ~18s/epoch
# timing this budget is sized against -- identical here since
# train_shuffled_labels.py only adds one O(n_trials) permutation of the
# label arrays before training starts, negligible next to a training epoch.
source $HOME/my_env/bin/activate
export PYTHONNOUSERSITE=True
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONUNBUFFERED=1  # so epoch-by-epoch progress shows up in the log live, not just at exit
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK

echo "CUDA_VISIBLE_DEVICES = $CUDA_VISIBLE_DEVICES"
python -c "import torch; print('torch', torch.__version__, 'cuda available:', torch.cuda.is_available())"

cd $HOME/my_project/Transformer_Project

# Overridable via: sbatch --export=ALL,SESSION=...,REGION=...,SEED=...,SPLIT_SEED=...,BUFFER_MS=... scripts/train_shuffled_labels.sbatch
SESSION="${SESSION:-763673393}"
REGION="${REGION:-HVA}"
SEED="${SEED:-0}"
BUFFER_MS="${BUFFER_MS:-0}"
SPLIT_SEED_ARG=""
if [ -n "$SPLIT_SEED" ]; then
    SPLIT_SEED_ARG="--split-seed $SPLIT_SEED"
fi
echo "SESSION=$SESSION REGION=$REGION SEED=$SEED SPLIT_SEED=${SPLIT_SEED:-<same as SEED>} BUFFER_MS=$BUFFER_MS"
python scripts/train_shuffled_labels.py --session "$SESSION" --region "$REGION" --seed "$SEED" --epochs 200 --device cpu --buffer-ms "$BUFFER_MS" $SPLIT_SEED_ARG
