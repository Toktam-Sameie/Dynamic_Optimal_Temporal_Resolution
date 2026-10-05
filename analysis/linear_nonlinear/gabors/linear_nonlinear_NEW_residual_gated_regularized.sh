#!/usr/bin/env bash
mkdir -p logs  # SLURM output/error files (see the .sbatch headers)

# 1) Define all the session IDs you want to process
# done :757216464  757970808  761418226  732592105 754829445 
fusion_lambda_l2=1  #1e9 , 1e-3
SESSION_IDS=(757216464)
#757216464 757970808 763673393 754312389 761418226 799864342 759883607 754829445 732592105 737581020 767871931
# 2) Loop over each session
for SESSION_ID in "${SESSION_IDS[@]}"; do
  echo "Submitting jobs for session $SESSION_ID …"
  for bin_size in 5; do #125 30 10 90 40 15 70 50 20 25 ##### 50 
    for BR in HVA; do #HVA VISp LGd HPF
      sbatch linear_nonlinear_NEW_residual_gated_regularized.sbatch \
        "$SESSION_ID" "$BR" "$bin_size" "$fusion_lambda_l2"
    done
  done

done

