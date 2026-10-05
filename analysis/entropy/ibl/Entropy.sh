#!/usr/bin/env bash
mkdir -p logs  # SLURM output/error files (see the .sbatch headers)

for SESSION_ID in {0..10}; do
  echo "Submitting jobs for session $SESSION_ID …"

  for BR in HVA VISp LGd HPF; do #HVA VISp LGd HPF
    for bin_size in 1 2 5 10 25 50; do #1 2 5 10 25 50
      sbatch Entropy.sbatch \
               "$SESSION_ID" "$BR" "$bin_size"
    done
  done

done
