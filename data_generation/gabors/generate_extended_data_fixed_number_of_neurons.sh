#!/usr/bin/env bash
mkdir -p logs  # SLURM output/error files (see the .sbatch headers)

# 1) Define all the session IDs you want to process
SESSION_IDS=(732592105 737581020 739448407 742951821 743475441 744228101 750332458 750749662 754312389 754829445 757216464 757970808 759883607 761418226 763673393 799864342 766640955 767871931 768515987 771160300 771990200 774875821 778240327 778998620 779839471 781842082 793224716 819186360 821695405 847657808)
# 2) Loop over each session
for SESSION_ID in "${SESSION_IDS[@]}"; do
  echo "Submitting jobs for session $SESSION_ID …"
  
  for i in 0 1 2; do
    for j in 0 1 2; do
      for BR in HVA VISp LGd HPF; do #HVA VISp LGd HPF
        CURDIR="Initial_Data_${i}_${j}_order_classes"
        sbatch generate_extended_data_fixed_number_of_neurons.sbatch \
               "$SESSION_ID" "$BR" "$CURDIR"
      done
    done
  done

done

