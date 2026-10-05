#!/usr/bin/env bash
mkdir -p logs  # SLURM output/error files (see the .sbatch headers)

for SESSION_ID in {0..20}; do
  for BR in VISp VISal VISam VISl VISpm VISrl; do #VISp VISal VISam
    for bin_size in 1 2 3 4 5; do #1 2 3 4 5
      sbatch Entropy_combined_freq.sbatch "$SESSION_ID" "$BR" "$bin_size"
    done
  done

done
 
