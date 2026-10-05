#!/usr/bin/env bash
mkdir -p logs  # SLURM output/error files (see the .sbatch headers)

# 1) Define all the session IDs you want to process
# 2) Loop over each session
for SESSION_ID in 0 1 2 3; do #3
  echo "Submitting jobs for session $SESSION_ID …"
  for bin_size in 25; do #10
    for BR in HVA VISp LGd HPF; do #HVA VISp LGd HPF
      CURDIR="Initial_Data_class_{class_id}"
        sbatch linear_nonlinear_lambda_grid_drifting_gratings_combined_opposite_directions.sbatch \
             "$SESSION_ID" "$BR" "$CURDIR" "$bin_size"

    done
  done

done
