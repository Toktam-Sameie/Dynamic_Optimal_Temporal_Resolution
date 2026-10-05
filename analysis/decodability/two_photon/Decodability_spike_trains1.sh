#!/usr/bin/env bash
mkdir -p logs  # SLURM output/error files (see the .sbatch headers)

for SESSION_ID in 6; do
  for BR in VISp VISal VISam; do #VISp VISal VISam VISl VISpm VISrl
    for i in 0 1; do
    CURDIR="Initial_Data_class_${i}"
      for window_size in 5 10; do #10 50
        for frequency in 1 2 4 8; do #1 2 4 8 15
          sbatch Decodability_spike_trains1.sbatch \
          "$SESSION_ID" "$BR" "$CURDIR" "$window_size" "$frequency"
        done
      done
    done
  done

done
