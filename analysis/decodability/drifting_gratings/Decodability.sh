#!/usr/bin/env bash
mkdir -p logs  # SLURM output/error files (see the .sbatch headers)

# 1) Define all the session IDs you want to process
# 2) Loop over each session
for SESSION_ID in 2 3; do #3
  echo "Submitting jobs for session $SESSION_ID …"
  
  for i in 0 1; do #10
    for freq in 1 2 4 8 15; do
      for BR in HVA VISp LGd HPF; do #HVA VISp LGd HPF
        CURDIR="Initial_Data_class_${i}"
        for window_size in 25; do #10 50
          sbatch Decodability.sbatch \
               "$SESSION_ID" "$BR" "$freq" "$CURDIR" "$window_size"
        done
      done
    done
  done

done
