#!/usr/bin/env bash
mkdir -p logs  # SLURM output/error files (see the .sbatch headers)

# 1) Define all the session IDs you want to process
#SESSION_IDS=(757216464 757970808 763673393 754312389 761418226)
SESSION_IDS=(732592105 737581020 739448407 742951821 743475441 744228101 750332458 750749662 754312389 754829445 757216464 757970808 759883607 761418226 763673393 799864342 766640955 767871931 768515987)
#SESSION_IDS=(757216464)
#757216464 757970808 763673393 754312389 761418226 799864342 759883607 754829445 732592105 737581020 767871931
# 2) Loop over each session
for SESSION_ID in "${SESSION_IDS[@]}"; do
  echo "Submitting jobs for session $SESSION_ID …"
  
  for i in 0 1 2; do
    for j in 0 1 2; do
      for BR in VISp LGd HPF; do #HVA VISp LGd HPF
        CURDIR="Initial_Data_${i}_${j}_order_classes"
        sbatch generate_extended_data.sbatch \
               "$SESSION_ID" "$BR" "$CURDIR"
      done
    done
  done

done

