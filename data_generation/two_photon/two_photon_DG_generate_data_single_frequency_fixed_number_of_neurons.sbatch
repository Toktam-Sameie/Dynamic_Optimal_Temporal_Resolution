#!/bin/bash

#SBATCH --job-name=brain_region_processing
#SBATCH --output=logs/output_%A_%a.log
#SBATCH --error=logs/error_%A_%a.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=10G
#SBATCH --time=02:00:00
#SBATCH --partition=short
#SBATCH --array=0
#SBATCH --mail-user=YOUR_EMAIL
#SBATCH --mail-type=ALL

# Load the virtual environment
source $HOME/my_env/bin/activate
export PYTHONNOUSERSITE=True
export PYTHONPATH=$HOME/my_env/lib/python3.9/site-packages

# User inputs
session_id="$1"         # e.g., 763673393
BR="$2"               # 'Right' or 'Left'
#current_directory="$3"

# Run the script
python3 -u two_photon_DG_generate_data_single_frequency_fixed_number_of_neurons.py \
    "$session_id" "$BR" 



