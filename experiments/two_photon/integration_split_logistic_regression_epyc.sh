#!/usr/bin/env bash
mkdir -p logs  # SLURM output/error files (see the .sbatch headers)

for SESSION_ID in {0..10}; do
  for i in 0 1; do
    for BR in VISp; do #VISl VISpm VISrl
      CURDIR="Initial_Data_class_${i}"
      sbatch integration_split_logistic_regression_epyc.sbatch \
               "$SESSION_ID" "$BR" "$CURDIR"
    done
  done

done
