#!/usr/bin/env bash
mkdir -p logs  # SLURM output/error files (see the .sbatch headers)

for SESSION_ID in {0..20}; do
  for BR in VISp VISal VISam VISl VISpm VISrl; do #VISp VISal VISam VISl VISpm VISrl
    for frequency in  1 2 4 8 15; do #1 2 4 8 15
      for window_size in 5 10; do ##5 10
        sbatch Signal_Noise_Correlation.sbatch \
          "$SESSION_ID" "$BR" "$frequency" "$window_size"
      done
    done
  done

done
