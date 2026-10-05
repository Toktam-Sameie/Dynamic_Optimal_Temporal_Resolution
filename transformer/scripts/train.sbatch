#!/bin/bash

#SBATCH --job-name=spike_transformer_v1
#SBATCH --output=$HOME/bigdata/Transformer_Project/logs/output_%j.log
#SBATCH --error=$HOME/bigdata/Transformer_Project/logs/error_%j.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=24:00:00
# NOTE: bumped from 3h -- with BUFFER_MS=250 the token sequence roughly
# triples (750ms window vs. 250ms) and self-attention cost scales
# quadratically in sequence length, so buffered runs are much slower per
# epoch than the buffer_ms=0 runs (~1.5-4h) that motivated the original 3h
# limit. 24h gives real headroom on the epyc partition (7-day default cap,
# 30-day max) without needing per-run tuning.
#SBATCH --partition=epyc

# NOTE: short_gpu currently hands out RTX PRO 6000 Blackwell (sm_120) nodes,
# which the installed torch 2.5.1+cu121 build (sm_50-sm_90) cannot run on
# ("no kernel image is available for execution on the device"). Falling back
# to CPU here; revisit once we need GPU throughput for multi-session
# training (either a newer torch/cuda build, or a SLURM constraint that
# excludes the Blackwell nodes).
#
# Since preprocess.py started pooling all 9 Gabor location groups per
# (session, region) (~3645 trials instead of 405, see scripts/preprocess.py),
# one epoch takes ~18s on CPU instead of ~2s, so this moved off the `short`
# partition (2h cap, too tight against a 200-epoch worst case) onto `epyc`
# (7-day cap) with --patience early stopping in train.py doing the actual
# time-limiting in practice.
source $HOME/my_env/bin/activate
export PYTHONNOUSERSITE=True
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONUNBUFFERED=1  # so epoch-by-epoch progress shows up in the log live, not just at exit
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK

echo "CUDA_VISIBLE_DEVICES = $CUDA_VISIBLE_DEVICES"
python -c "import torch; print('torch', torch.__version__, 'cuda available:', torch.cuda.is_available())"

cd $HOME/my_project/Transformer_Project

# Overridable via: sbatch --export=ALL,SESSION=...,REGION=...,SEED=...,SPLIT_SEED=...,BUFFER_MS=... scripts/train.sbatch
SESSION="${SESSION:-763673393}"
REGION="${REGION:-VISp}"
SEED="${SEED:-0}"
BUFFER_MS="${BUFFER_MS:-0}"
SPLIT_SEED_ARG=""
if [ -n "$SPLIT_SEED" ]; then
    SPLIT_SEED_ARG="--split-seed $SPLIT_SEED"
fi
echo "SESSION=$SESSION REGION=$REGION SEED=$SEED SPLIT_SEED=${SPLIT_SEED:-<same as SEED>} BUFFER_MS=$BUFFER_MS"
python scripts/train.py --session "$SESSION" --region "$REGION" --seed "$SEED" --epochs 200 --device cpu --buffer-ms "$BUFFER_MS" $SPLIT_SEED_ARG
