#!/usr/bin/env bash
mkdir -p logs  # SLURM output/error files (see the .sbatch headers)

for SESSION_ID in 5; do #{0..10}
  for BR in HVA VISp LGd HPF; do #HVA VISp LGd HPF
    for window_size in 50; do #10 50
      for C_REG in 1e-3 3e-3 1e-2 3e-2 1e-1 3e-1 1 3 10; do 
	for i in 0 1; do
	dir="classification_${i}"
          sbatch Decodability_spike_trains.sbatch \
            "$SESSION_ID" "$BR" "$window_size" "$C_REG" "$dir"
        done
      done
    done
  done

done
