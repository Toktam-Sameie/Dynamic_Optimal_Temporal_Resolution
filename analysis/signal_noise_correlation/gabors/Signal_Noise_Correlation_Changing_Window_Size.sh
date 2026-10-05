#!/usr/bin/env bash
mkdir -p logs  # SLURM output/error files (see the .sbatch headers)

# 1) Define all the session IDs you want to process
SESSION_IDS=(3) #1 2 3 4 5 6 7 8 9
for SESSION_ID in "${SESSION_IDS[@]}"; do
  echo "Submitting jobs for session $SESSION_ID …"
  for i in 0 1 2; do #0 1 2
    for j in 0 1 2; do # 0 1 2
      for BR in HPF; do #HVA VISp LGd HPF
        CURDIR="Initial_Data_${i}_${j}_order_classes"
          sbatch Signal_Noise_Correlation_Changing_Window_Size.sbatch \
               "$SESSION_ID" "$BR" "$CURDIR"
      done
    done
  done

done

