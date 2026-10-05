#!/bin/bash

#SBATCH --job-name=spike_transformer_epochcorr
#SBATCH --output=$HOME/bigdata/Transformer_Project/logs/output_%j.log
#SBATCH --error=$HOME/bigdata/Transformer_Project/logs/error_%j.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=24:00:00
#SBATCH --partition=epyc

# See scripts/train.sbatch for the CPU-fallback/24h rationale. Same base
# training as train.py plus a per-epoch attention extraction every
# CORR_EVERY epochs (see scripts/train_epoch_attention_corr.py) -- extraction
# is forward-only and capped to CORR_MAX_TRIALS test trials, so it adds only
# a modest fraction of per-epoch training cost, not a second full pass.
source $HOME/my_env/bin/activate
export PYTHONNOUSERSITE=True
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONUNBUFFERED=1
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK

cd $HOME/my_project/Transformer_Project

# Overridable via:
#   sbatch --export=ALL,SESSION=...,REGION=...,SEED=...,BUFFER_MS=...,CORR_EVERY=...,CORR_MAX_TRIALS=... scripts/train_epoch_attention_corr.sbatch
SESSION="${SESSION:-744228101}"
REGION="${REGION:-HVA}"
SEED="${SEED:-0}"
BUFFER_MS="${BUFFER_MS:-250}"
CORR_EVERY="${CORR_EVERY:-5}"
CORR_MAX_TRIALS="${CORR_MAX_TRIALS:-150}"
echo "SESSION=$SESSION REGION=$REGION SEED=$SEED BUFFER_MS=$BUFFER_MS CORR_EVERY=$CORR_EVERY CORR_MAX_TRIALS=$CORR_MAX_TRIALS"
python scripts/train_epoch_attention_corr.py --session "$SESSION" --region "$REGION" --seed "$SEED" \
    --epochs 200 --device cpu --buffer-ms "$BUFFER_MS" --corr-every "$CORR_EVERY" --corr-max-trials "$CORR_MAX_TRIALS"
