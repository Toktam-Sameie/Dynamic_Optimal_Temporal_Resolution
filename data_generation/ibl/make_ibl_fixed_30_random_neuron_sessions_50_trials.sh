#!/usr/bin/env bash
mkdir -p logs  # SLURM output/error files (see the .sbatch headers)

for SESSION_ID in {0..10}; do
  echo "Submitting jobs for session $SESSION_ID …"

  for BR in HVA VISp LGd HPF; do #HVA VISp LGd HPF
    for cls in 0 1; do
      CURDIR="classification_${cls}"
      sbatch make_ibl_fixed_30_random_neuron_sessions_50_trials.sbatch \
               "$SESSION_ID" "$BR" "$CURDIR"
    done
  done

done
