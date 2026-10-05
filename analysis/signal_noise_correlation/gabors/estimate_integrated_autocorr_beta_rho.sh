#!/usr/bin/env bash
mkdir -p logs  # SLURM output/error files (see the .sbatch headers)

# 1) Define all the session IDs you want to process
SESSION_IDS=(0 1 2 3 4 5 6 7 8 9) #1 2 3 4 5 6 7 8 9
for SESSION_ID in "${SESSION_IDS[@]}"; do
  echo "Submitting jobs for session $SESSION_ID …"
  for i in 0 1 2; do #0 1 2
    for j in 0 1 2; do # 0 1 2
      for BR in HVA VISp LGd HPF; do #HVA VISp LGd HPF
        CURDIR="Initial_Data_${i}_${j}_order_classes"
        for res in 1 2 5 10; do
          sbatch estimate_integrated_autocorr_beta_rho.sbatch \
               "$SESSION_ID" "$BR" "$res" "$CURDIR"
        done
      done
    done
  done

done

