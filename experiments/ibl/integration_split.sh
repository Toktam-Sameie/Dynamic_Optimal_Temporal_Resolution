#!/usr/bin/env bash
mkdir -p logs  # SLURM output/error files (see the .sbatch headers)
# 2) Loop over each session
for SESSION_ID in 0 1 2 3 4; do
  for i in 0 1; do #0 1 2
    for BR in HVA VISp LGd HPF; do #HVA VISp LGd HPF
      CURDIR="classification_${i}"
      sbatch integration_split.sbatch \
               "$SESSION_ID" "$BR" "$CURDIR"
    done
  done

done

