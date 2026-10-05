#!/bin/bash

#SBATCH --job-name=spike_transformer_multisession
#SBATCH --output=$HOME/bigdata/Transformer_Project/logs/output_%j.log
#SBATCH --error=$HOME/bigdata/Transformer_Project/logs/error_%j.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=7-00:00:00
#SBATCH --partition=epyc

# See scripts/train.sbatch for the CPU-fallback rationale (Blackwell GPU
# nodes incompatible with installed torch build).
#
# Bigger mem/time budget than train.sbatch: multi-session pools whichever
# sessions have a cache for REGION, and per-epoch cost scales with the
# *total* trials pooled across sessions (every session's batches are
# concatenated and shuffled each epoch, see train_multi_session.py's
# `epoch_batches` loop) as well as being dominated per-batch by whichever
# session has the most neurons (self-attention is O(L^2) in token-sequence
# length, which scales with neuron count) -- e.g. region HVA includes a
# 337-neuron session vs VISp's max of 73. With 19 sessions now cached for
# HVA (vs the 2 the original 10h budget was sized for), a full run can take
# on the order of a day+, so this uses the epyc partition's 7-day cap as
# the time budget and relies on --patience early stopping in
# train_multi_session.py to end the run sooner in practice.
source $HOME/my_env/bin/activate
export PYTHONNOUSERSITE=True
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONUNBUFFERED=1  # so epoch-by-epoch progress shows up in the log live, not just at exit
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK

echo "CUDA_VISIBLE_DEVICES = $CUDA_VISIBLE_DEVICES"
python -c "import torch; print('torch', torch.__version__, 'cuda available:', torch.cuda.is_available())"

cd $HOME/my_project/Transformer_Project

# Overridable via: sbatch --export=ALL,REGION=...,SEED=...,SESSIONS=... scripts/train_multi_session.sbatch
REGION="${REGION:-VISp}"
SEED="${SEED:-0}"
SESSIONS_ARG=""
if [ -n "$SESSIONS" ]; then
    SESSIONS_ARG="--sessions $SESSIONS"
fi
echo "REGION=$REGION SEED=$SEED SESSIONS=${SESSIONS:-<auto-discover>}"
python scripts/train_multi_session.py --region "$REGION" --seed "$SEED" --epochs 200 --device cpu $SESSIONS_ARG
