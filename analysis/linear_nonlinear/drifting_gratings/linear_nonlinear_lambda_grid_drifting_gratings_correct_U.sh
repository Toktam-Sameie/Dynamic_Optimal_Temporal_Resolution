#!/usr/bin/env bash
mkdir -p logs  # SLURM output/error files (see the .sbatch headers)

# 1) Define all the session IDs you want to process
# 2) Loop over each session
CLASS_ARG="all"
for SESSION_ID in 0; do #3
  echo "Submitting jobs for session $SESSION_ID …"
  for bin_size in 15 25; do #10
    for BR in HVA; do #HVA VISp LGd HPF
      CURDIR="Initial_Data_class_{class_id}"
        sbatch linear_nonlinear_lambda_grid_drifting_gratings_correct_U.sbatch \
             "$SESSION_ID" "$BR" "$CURDIR" "$CLASS_ARG" "$bin_size"

    done
  done

done
