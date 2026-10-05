#!/usr/bin/env bash
mkdir -p logs  # SLURM output/error files (see the .sbatch headers)

for SESSION_ID in 0 1 2 3; do
  echo "Submitting LN natural-scenes jobs for session $SESSION_ID ..."

  for BR in HVA VISp LGd HPF; do #HVA VISp LGd HPF
    for BIN_SIZE in 25; do

      sbatch linear_nonlinear_lambda_grid_NS.sbatch \
             "$SESSION_ID" "$BR" "Initial_Data_group_{ci}_classes" "$BIN_SIZE"

    done
  done
done
