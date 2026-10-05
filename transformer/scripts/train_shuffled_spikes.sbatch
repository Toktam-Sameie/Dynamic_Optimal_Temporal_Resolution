#!/bin/bash

#SBATCH --job-name=spike_transformer_shufspikes
#SBATCH --output=$HOME/bigdata/Transformer_Project/logs/output_%j.log
#SBATCH --error=$HOME/bigdata/Transformer_Project/logs/error_%j.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=20G
#SBATCH --time=24:00:00
#SBATCH --partition=epyc

# See scripts/train.sbatch for the CPU-fallback rationale. Bumped to 24h
# (from an earlier 3h) since a BUFFER_MS=250 run roughly triples the token
# sequence length and self-attention cost scales quadratically -- same
# reasoning as scripts/train.sbatch's bump. --mem bumped to 20G (from 8G,
# same as train.sbatch/train_shuffled_labels.sbatch use) because
# shuffle_spike_times() holds a full extra copy of d.spikes on top of the
# original -- at BUFFER_MS=250 (750ms window) this OOM-killed every job at
# 8G, right after the baseline, at model-training start (confirmed via
# sacct/error logs: all 19 buf250 shuffled-spikes jobs hit OUT_OF_MEMORY).
source $HOME/my_env/bin/activate
export PYTHONNOUSERSITE=True
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONUNBUFFERED=1  # so epoch-by-epoch progress shows up in the log live, not just at exit
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK

echo "CUDA_VISIBLE_DEVICES = $CUDA_VISIBLE_DEVICES"
python -c "import torch; print('torch', torch.__version__, 'cuda available:', torch.cuda.is_available())"

cd $HOME/my_project/Transformer_Project

# Overridable via: sbatch --export=ALL,SESSION=...,REGION=...,SEED=...,SPLIT_SEED=...,BUFFER_MS=... scripts/train_shuffled_spikes.sbatch
SESSION="${SESSION:-763673393}"
REGION="${REGION:-HVA}"
SEED="${SEED:-0}"
BUFFER_MS="${BUFFER_MS:-0}"
SPLIT_SEED_ARG=""
if [ -n "$SPLIT_SEED" ]; then
    SPLIT_SEED_ARG="--split-seed $SPLIT_SEED"
fi
echo "SESSION=$SESSION REGION=$REGION SEED=$SEED SPLIT_SEED=${SPLIT_SEED:-<same as SEED>} BUFFER_MS=$BUFFER_MS"
python scripts/train_shuffled_spikes.py --session "$SESSION" --region "$REGION" --seed "$SEED" --epochs 200 --device cpu --buffer-ms "$BUFFER_MS" $SPLIT_SEED_ARG
