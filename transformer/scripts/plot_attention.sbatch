#!/bin/bash

#SBATCH --job-name=spike_transformer_attention
#SBATCH --output=$HOME/bigdata/Transformer_Project/logs/output_%j.log
#SBATCH --error=$HOME/bigdata/Transformer_Project/logs/error_%j.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --partition=epyc

source $HOME/my_env/bin/activate
export PYTHONNOUSERSITE=True
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONUNBUFFERED=1
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK

cd $HOME/my_project/Transformer_Project

# Overridable via:
#   sbatch --export=ALL,CHECKPOINT=...,SESSIONS=...,REGION=...,SEED=... scripts/plot_attention.sbatch
CHECKPOINT="${CHECKPOINT:-checkpoints/763673393_HVA_seed0.pt}"
SESSIONS="${SESSIONS:-763673393}"
REGION="${REGION:-HVA}"
SEED="${SEED:-0}"
echo "CHECKPOINT=$CHECKPOINT SESSIONS=$SESSIONS REGION=$REGION SEED=$SEED"
python scripts/plot_attention.py --checkpoint "$CHECKPOINT" --sessions "$SESSIONS" \
    --region "$REGION" --seed "$SEED" --device cpu
