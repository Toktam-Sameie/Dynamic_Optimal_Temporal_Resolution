#!/usr/bin/env bash
mkdir -p logs  # SLURM output/error files (see the .sbatch headers)

for SESSION_ID in {0..50}; do
  for BR in VISp VISal VISam VISl VISpm VISrl; do #VISp VISal VISam VISl VISpm VISrl
    sbatch two_photon_DG_generate_data_single_frequency_fixed_number_of_neurons.sbatch \
        "$BR" "$SESSION_ID"
  done

done
