#!/bin/bash

#SBATCH --job-name=spike_cnn
#SBATCH --output=$HOME/bigdata/Transformer_Project/logs/output_%j.log
#SBATCH --error=$HOME/bigdata/Transformer_Project/logs/error_%j.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=20G
# NOTE: 20G default (not train.sbatch's original 8G) since this comparison
# is meant to run at --buffer-ms 250 across all 19 sessions including the
# largest (337 neurons) -- see transformer-project-job-run-health on 8G
# OOMing high-neuron-count sessions for the Transformer; SpikeCNN's dense
# (n_neurons, n_time) input is a comparable or larger per-trial memory
# footprint than the Transformer's sparse tokens, so start conservative.
#SBATCH --time=24:00:00
#SBATCH --partition=epyc

source $HOME/my_env/bin/activate
export PYTHONNOUSERSITE=True
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONUNBUFFERED=1
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export TMPDIR=$HOME/bigdata/tmp_work  # see transformer-project-job-run-health: shared /scratch fills up

python -c "import torch; print('torch', torch.__version__, 'cuda available:', torch.cuda.is_available())"

cd $HOME/my_project/Transformer_Project

# Overridable via: sbatch --export=ALL,SESSION=...,REGION=...,SEED=...,BUFFER_MS=... scripts/train_cnn.sbatch
SESSION="${SESSION:-763673393}"
REGION="${REGION:-HVA}"
SEED="${SEED:-0}"
BUFFER_MS="${BUFFER_MS:-250}"
echo "SESSION=$SESSION REGION=$REGION SEED=$SEED BUFFER_MS=$BUFFER_MS"
python scripts/train_cnn.py --session "$SESSION" --region "$REGION" --seed "$SEED" --epochs 200 --device cpu --buffer-ms "$BUFFER_MS"
