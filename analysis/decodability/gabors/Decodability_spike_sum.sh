#!/usr/bin/env bash
mkdir -p logs  # SLURM output/error files (see the .sbatch headers)

# 1) Define all the session IDs you want to process
SESSION_IDS=(0)
#757216464 757970808 763673393 754312389 761418226 799864342 759883607 754829445 732592105 737581020 767871931
# 2) Loop over each session
for SESSION_ID in "${SESSION_IDS[@]}"; do
  echo "Submitting jobs for session $SESSION_ID …"
  
  for i in 0; do #0 1 2
    for j in 0; do # 0 1 2
      for BR in HVA; do #HVA VISp LGd HPF
        CURDIR="Initial_Data_${i}_${j}_order_classes"
        for window_size in 10; do #1 2 5 10 25 50
          sbatch Decodability_spike_sum.sbatch \
               "$SESSION_ID" "$BR" "$CURDIR" "$window_size"
        done
      done
    done
  done

done
