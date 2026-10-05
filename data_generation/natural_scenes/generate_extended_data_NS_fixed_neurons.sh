#!/usr/bin/env bash
mkdir -p logs  # SLURM output/error files (see the .sbatch headers)

# 1) Define all the session IDs you want to process
SESSION_IDS=(732592105 737581020 739448407 742951821 743475441 744228101 750332458 750749662 754312389 754829445 757216464 757970808 759883607 761418226 763673393 799864342)
# 737581020 739448407 742951821 743475441 744228101 750332458 750749662 754312389 754829445 757216464 757970808 759883607 761418226 763673393 799864342


# 2) Loop over each session
for SESSION_ID in "${SESSION_IDS[@]}"; do
  for br in HVA VISp LGd HPF;do #HVA VISp LGd HPF
  
  # slide over center-point grid
    for i in {0..9}; do
    
      CURDIR="Initial_Data_group_${i}_classes"

      # run both Left and Right here, with two sbatch calls each
      
      sbatch generate_extended_data_NS_fixed_neurons.sbatch \
               "$SESSION_ID" "$br" "$CURDIR"
    done
  done

done


