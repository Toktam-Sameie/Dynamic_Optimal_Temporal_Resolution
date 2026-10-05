#!/usr/bin/env bash
mkdir -p logs  # SLURM output/error files (see the .sbatch headers)

# 1) Define all the session IDs you want to process
SESSION_IDS=(3)
#757216464 757970808 763673393 754312389 761418226 799864342 759883607 754829445 732592105 737581020 767871931
# 2) Loop over each session
for SESSION_ID in "${SESSION_IDS[@]}"; do
  echo "Submitting jobs for session $SESSION_ID …"
  
  for i in 0 1; do #0 1 
    for freq in 1 2 4 8 15; do # 1 2 4 8 15
      for BR in HVA VISp LGd HPF; do #HVA VISp LGd HPF
        for C_REG in 0.1; do #0.0001 0.001 0.01 0.1 1.0 10.0 100
          CURDIR="Initial_Data_class_${i}"
          sbatch integration_split_fixed_neurons.sbatch \
               "$SESSION_ID" "$BR" "$freq" "$CURDIR" "$C_REG"
        done
      done
    done
  done

done

