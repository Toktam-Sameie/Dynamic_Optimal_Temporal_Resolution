#!/usr/bin/env bash

for SESSION_ID in 0 1 2 3; do
  echo "Submitting LN natural-scenes jobs for session $SESSION_ID ..."

  for BR in HVA VISp LGd HPF; do #HVA VISp LGd HPF
    for BIN_SIZE in 5 15; do

      sbatch linear_nonlinear_lambda_grid_NS.sbatch \
             "$SESSION_ID" "$BR" "Initial_Data_group_{ci}_classes" "$BIN_SIZE"

    done
  done
done
