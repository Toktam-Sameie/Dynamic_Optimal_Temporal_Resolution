#!/usr/bin/env bash
mkdir -p logs  # SLURM output/error files (see the .sbatch headers)

# 1) Define all the session IDs you want to process
# 2) Loop over each session
for SESSION_ID in 0 1 2 3; do
  echo "Submitting jobs for session $SESSION_ID …"
  
  for i in {0..10}; do #0 1 2
    for BR in HVA VISp LGd HPF; do #HVA VISp LGd HPF
      CURDIR="Initial_Data_group_${i}_classes"
      for bin_size in 1 2 5 10 25 50; do #1 2 5 10 25 50
        sbatch Entropy.sbatch \
               "$SESSION_ID" "$BR" "$CURDIR" "$bin_size"
      done
    done
  done

done
