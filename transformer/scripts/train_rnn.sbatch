#!/bin/bash

#SBATCH --job-name=spike_rnn
#SBATCH --output=$HOME/bigdata/Transformer_Project/logs/output_%j.log
#SBATCH --error=$HOME/bigdata/Transformer_Project/logs/error_%j.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=20G
#SBATCH --time=48:00:00
# NOTE: SpikeLSTM steps a Python loop over every one of the 750 (buf250)
# timesteps -- measured ~130-195s per "epoch" (train fwd+bwd + train/val
# eval fwd) on the SMALLEST session (93 neurons) interactively, i.e.
# ~7-11h for a full 200-epoch run. Cost is driven by T (fixed at 750 for
# every buf250 session), not neuron count, so all 19 sessions should be in
# a similar ballpark -- but 48h instead of train.sbatch's 24h to be safe
# until a real run confirms this on a larger session. See conversation
# record / src/model_rnn.py's docstring for why this is slow (hand-rolled
# cell loop, needed to expose forget-gate activations) and disclosed as a
# real cost, not a bug.
#SBATCH --partition=epyc

source $HOME/my_env/bin/activate
export PYTHONNOUSERSITE=True
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONUNBUFFERED=1
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export TMPDIR=$HOME/bigdata/tmp_work

python -c "import torch; print('torch', torch.__version__, 'cuda available:', torch.cuda.is_available())"

cd $HOME/my_project/Transformer_Project

# Overridable via: sbatch --export=ALL,SESSION=...,REGION=...,SEED=...,BUFFER_MS=... scripts/train_rnn.sbatch
SESSION="${SESSION:-763673393}"
REGION="${REGION:-HVA}"
SEED="${SEED:-0}"
BUFFER_MS="${BUFFER_MS:-250}"
echo "SESSION=$SESSION REGION=$REGION SEED=$SEED BUFFER_MS=$BUFFER_MS"
# --batch-size 64 (not train_rnn.py's default 16): measured faster wall
# time per epoch interactively (194.2s -> 133.8s on the smallest session)
# since fewer, larger batches means fewer repeats of the O(T) sequential
# loop per epoch -- see conversation record.
python scripts/train_rnn.py --session "$SESSION" --region "$REGION" --seed "$SEED" --epochs 200 --device cpu --buffer-ms "$BUFFER_MS" --batch-size 64
