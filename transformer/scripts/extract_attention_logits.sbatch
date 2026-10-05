#!/bin/bash

#SBATCH --job-name=spike_transformer_attn_logits
#SBATCH --output=$HOME/bigdata/Transformer_Project/logs/output_%j.log
#SBATCH --error=$HOME/bigdata/Transformer_Project/logs/error_%j.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=03:00:00
#SBATCH --partition=epyc

# Runs scripts/extract_attention_logits.py for every real seed0/buf250
# checkpoint in one job (~13 sessions, ~6-7min each based on the existing
# extract_attn_* jobs' timing -- see job-run-health memory) -- no args, the
# script auto-discovers sessions from checkpoints/*_HVA_seed0_buf250.pt.
source $HOME/my_env/bin/activate
export PYTHONNOUSERSITE=True
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONUNBUFFERED=1
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK

cd $HOME/my_project/Transformer_Project
python scripts/extract_attention_logits.py
