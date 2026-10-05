#!/bin/bash

#SBATCH --job-name=spike_transformer_qknorm
#SBATCH --output=$HOME/bigdata/Transformer_Project/logs/output_%j.log
#SBATCH --error=$HOME/bigdata/Transformer_Project/logs/error_%j.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --partition=epyc

# QK-norm, no-softmax attention variant (scripts/train_qknorm_attention.py,
# src/model_qknorm.py) -- 4 layers x 1 head, plain 250ms (buffer_ms=0) cache,
# ~18s/epoch measured on the unbuffered data (much faster than the buf250
# softmax runs' sequences), so 4h is a generous ceiling even without early
# stopping kicking in first (patience=20, default).
source $HOME/my_env/bin/activate
export PYTHONNOUSERSITE=True
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONUNBUFFERED=1
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK

cd $HOME/my_project/Transformer_Project

# Overridable via: sbatch --export=ALL,SESSION=...,REGION=...,SEED=... scripts/train_qknorm_attention.sbatch
SESSION="${SESSION:-763673393}"
REGION="${REGION:-HVA}"
SEED="${SEED:-0}"
echo "SESSION=$SESSION REGION=$REGION SEED=$SEED"
python scripts/train_qknorm_attention.py --session "$SESSION" --region "$REGION" --seed "$SEED" \
    --epochs 200 --device cpu --buffer-ms 0
