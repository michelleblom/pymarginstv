#!/bin/bash
# Ablation of combine-dive: the C++ program from the combine-dive branch on
# the 2007 Glasgow wards and the Minneapolis Board of Estimation and Taxation
# elections, with merged MINLPs at leaves (-m, no -nominlps). Each array task
# runs one contest under one setting:
#   A0  every improvement (the baseline)
#   A1  A0 without -dive
#   A2  A0 without -sumq
#   A3  A0 without -multielim
#   A4  A0 without -sumnq
#   A5  A0 without -elimnq
#   A6  A0 without -dlbc (no displacement bound)
#   A7  A0 without -lse
# Task i runs contest i / 8 under setting A(i % 8).
# Usage: sbatch run_ablation_combine_dive.slurm
#   PC (nodes expanded per step, default 16) and LIMIT (search limit in
#   seconds, default 7200) can be set with e.g. --export=ALL,PC=8,LIMIT=3600.
#   Keep --cpus-per-task about equal to PC. Run a subset with e.g.
#   --array=0-7 (every setting on the first contest).

#SBATCH --job-name=ablation
#SBATCH --account=sz64
#SBATCH --array=0-199

# One program per task, one thread per frontier node expanded each step
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16

#SBATCH --mem-per-cpu=2000

# 2 hour search limit plus time to start up, finish the last step and write
# the summary
#SBATCH --time=0-03:00:00

#SBATCH --mail-user=michelle.blom@democracydevelopers.org.au
#SBATCH --mail-type=END
#SBATCH --mail-type=FAIL

# %A = array job id, %a = task number
#SBATCH --output=ablation-%A_%a.out
#SBATCH --error=ablation-%A_%a.err


BIN=$HOME/sz64/combine-dive/cpp/build/marginstv
DATA=$HOME/sz64_scratch/data
PC=${PC:-16}
LIMIT=${LIMIT:-7200}

FILES=(Scotland/2007/GCC_07_Anderson_ballots.txt
       Scotland/2007/GCC_07_Baillieston_ballots.txt
       Scotland/2007/GCC_07_Calton_ballots.txt
       Scotland/2007/GCC_07_Canal_ballots.txt
       Scotland/2007/GCC_07_Craigton_ballots.txt
       Scotland/2007/GCC_07_Drumchapel_ballots.txt
       Scotland/2007/GCC_07_EastCentre_ballots.txt
       Scotland/2007/GCC_07_Garscadden_ballots.txt
       Scotland/2007/GCC_07_Govan_ballots.txt
       Scotland/2007/GCC_07_GreaterPollock_ballots.txt
       Scotland/2007/GCC_07_Hillhead_ballots.txt
       Scotland/2007/GCC_07_Langside_ballots.txt
       Scotland/2007/GCC_07_Linn_ballots.txt
       Scotland/2007/GCC_07_Maryhill_ballots.txt
       Scotland/2007/GCC_07_Newlands_ballots.txt
       Scotland/2007/GCC_07_NorthEast_ballots.txt
       Scotland/2007/GCC_07_Partick_ballots.txt
       Scotland/2007/GCC_07_Pollockshields_ballots.txt
       Scotland/2007/GCC_07_Shettleston_ballots.txt
       Scotland/2007/GCC_07_SouthsideCentral_ballots.txt
       Scotland/2007/GCC_07_Springburn_ballots.txt
       Minneapolis/MPLS-2009-BET_2Seat_ParsedMB.txt
       Minneapolis/MPLS-2013-BET_2Seat_ParsedMB.txt
       Minneapolis/MPLS-2017-BET_2Seat_ParsedMB.txt
       Minneapolis/MPLS-2021-BET_2Seat_ParsedMB.txt)
NAMES=('Anderston/City 07' 'Baillieston 07' 'Calton 07' 'Canal 07'
       'Craigton 07' 'Drumchapel/Anniesland 07' 'East Centre 07'
       'Garscadden/Scotstounhill 07' 'Govan 07' 'Greater Pollok 07'
       'Hillhead 07' 'Langside 07' 'Linn 07' 'Maryhill/Kelvin 07'
       'Newlands/Auldburn 07' 'North East 07' 'Partick West 07'
       'Pollokshields 07' 'Shettleston 07' 'Southside Central 07'
       'Springburn 07'
       'Minneapolis BET 09' 'Minneapolis BET 13' 'Minneapolis BET 17'
       'Minneapolis BET 21')
SEATS=(4 4 3 4 4 4 4 4 4 4 4 3 4 4 3 4 4 3 4 4 3 2 2 2 2)

# The baseline's improvements; setting k > 0 leaves out item k.
IMPROVEMENTS=(-dive -sumq -multielim -sumnq -elimnq -dlbc -lse)

i=$SLURM_ARRAY_TASK_ID
c=$((i / 8))
k=$((i % 8))
FILE=${FILES[$c]}

FLAGS=(-m -eqlbc -useqprefix -prec_et)
for j in "${!IMPROVEMENTS[@]}"; do
    if [ $((j + 1)) -ne "$k" ]; then
        FLAGS+=("${IMPROVEMENTS[$j]}")
    fi
done

TAG="${FILE//\//}_A${k}_pc${PC}"
echo "Task $i: ${NAMES[$c]}, setting A$k: ${FLAGS[*]}"

"$BIN" -d "$DATA/$FILE" -s "${SEATS[$c]}" -displayname "${NAMES[$c]}" \
    -pc "$PC" -g 0.01 -agap 0 -limit "$LIMIT" "${FLAGS[@]}" \
    -threads "$SLURM_CPUS_PER_TASK" \
    -orders "orders_${TAG}.txt" \
    -log "log_${TAG}_cpp.log" \
    | tail -n 1 | sed "s/^/A${k}, /" > "summary_ablation_${TAG}.csv"
