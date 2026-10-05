#!/usr/bin/env bash
mkdir -p logs  # SLURM output/error files (see the .sbatch headers)

for SESSION_ID in {0..10}; do
  for BR in HVA VISp LGd HPF; do #HVA VISp LGd HPF
    for window_size in 15 20 30 40 50 90 150; do ##15 20 30 40 50 90 150
      sbatch Signal_Noise_Correlation.sbatch \
          "$SESSION_ID" "$BR" "$window_size"
    done
  done

done
