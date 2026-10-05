#!/bin/bash

#SBATCH --job-name=spike_transformer_attn_shuflabels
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
#   sbatch --export=ALL,CHECKPOINT=...,SESSION=...,REGION=...,SEED=...,BUFFER_MS=... scripts/plot_attention_shuffledlabels.sbatch
CHECKPOINT="${CHECKPOINT:-checkpoints/763673393_HVA_shuffledlabels_seed0_buf250.pt}"
SESSION="${SESSION:-763673393}"
REGION="${REGION:-HVA}"
SEED="${SEED:-0}"
BUFFER_MS="${BUFFER_MS:-250}"
echo "CHECKPOINT=$CHECKPOINT SESSION=$SESSION REGION=$REGION SEED=$SEED BUFFER_MS=$BUFFER_MS"
python scripts/plot_attention_shuffledlabels.py --checkpoint "$CHECKPOINT" --session "$SESSION" \
    --region "$REGION" --seed "$SEED" --buffer-ms "$BUFFER_MS" --device cpu
