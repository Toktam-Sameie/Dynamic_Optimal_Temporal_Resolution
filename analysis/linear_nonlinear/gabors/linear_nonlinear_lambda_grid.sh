#!/usr/bin/env bash
mkdir -p logs  # SLURM output/error files (see the .sbatch headers)
SESSION_IDS=(0 1 2 3 4) #1 2 3 4 5 6 7 8 9
for SESSION_ID in "${SESSION_IDS[@]}"; do
  echo "Submitting jobs for session $SESSION_ID …"
  for bin_size in 25; do #125 30 10 90 40 15 70 50 20 25 ##### 50 
    for BR in VISp; do #HVA VISp LGd HPF
      sbatch linear_nonlinear_lambda_grid.sbatch \
        "$SESSION_ID" "$BR" "$bin_size"
    done
  done

done

