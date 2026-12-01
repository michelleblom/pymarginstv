#!/bin/bash
# Ablation of -membership: the C++ program from the membership-minlp branch,
# one contest under one setting per array task. Every setting uses
# -membership with all bound improvements
# (-lse -eqlbc -dlbc -useqprefix -prec_et -sumq -multielim -sumnq -elimnq -m):
#   M0  -nominlps -dive        (membership-dive)
#   M1  -nominlps              (no dive)
#   M2  -nominlps -norefine    (outcomes with blocks are final; no dive is possible)
#   M3  MINLPs -dive           (merged MINLPs at outcomes)
#   M4  MINLPs                 (no dive)
#   M5  MINLPs -norefine
# Task i runs contest i / 6 under setting M(i % 6).
#
# Two contest sets (SET):
#   small  (default) 21 Glasgow 2007 wards and 4 Minneapolis BET elections,
#          150 tasks:
#            sbatch run_ablation_membership.slurm
#   senate 2025 Senate: 6 states and the 2 territories, 48 tasks, e.g.
#            sbatch --array=0-47 --cpus-per-task=64 --time=0-11:00:00 \
#                --export=ALL,SET=senate,PC=64,LIMIT=36000 run_ablation_membership.slurm
# BIN (the program), PC (nodes expanded per step, default 16) and LIMIT
# (search limit in seconds, default 7200) can be set with --export, e.g.
#   --export=ALL,BIN=$HOME/sz64/membership-dive-w-order/cpp/build/marginstv
# A build without -norefine and MINLP support (membership-dive) can run
# only M0 and M1: add --array=0,1,6,7,... to pick those tasks. Keep --cpus-per-task
# about equal to PC.

#SBATCH --job-name=memablation
#SBATCH --account=sz64
#SBATCH --array=0-149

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
#SBATCH --output=memablation-%A_%a.out
#SBATCH --error=memablation-%A_%a.err


# Program to run; any build of membership-minlp (or later) has every setting.
BIN=${BIN:-$HOME/sz64/membership-minlp/cpp/build/marginstv}
DATA=$HOME/sz64_scratch/data
PC=${PC:-16}
LIMIT=${LIMIT:-7200}
SET=${SET:-small}

if [ "$SET" = "senate" ]; then
    FILES=(FedAus25/FederalSenate2025NSW.json FedAus25/FederalSenate2025QLD.json
           FedAus25/FederalSenate2025SA.json FedAus25/FederalSenate2025TAS.json
           FedAus25/FederalSenate2025VIC.json FedAus25/FederalSenate2025WA.json
           FedAus25/2025ACT.json FedAus25/2025NT.json)
    NAMES=('NSW 25' 'QLD 25' 'SA 25' 'TAS 25' 'VIC 25' 'WA 25' 'ACT 25' 'NT 25')
    SEATS=(6 6 6 6 6 6 2 2)
else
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
fi

SETTINGS=("-nominlps -dive" "-nominlps" "-nominlps -norefine"
          "-dive" "" "-norefine")

i=$SLURM_ARRAY_TASK_ID
c=$((i / 6))
k=$((i % 6))
if [ "$c" -ge "${#FILES[@]}" ]; then
    echo "Task $i: no contest $c in set $SET"
    exit 0
fi
FILE=${FILES[$c]}

FLAGS=(-membership -m -lse -eqlbc -dlbc -useqprefix -prec_et
       -sumq -multielim -sumnq -elimnq ${SETTINGS[$k]})

TAG="${FILE//\//}_M${k}_pc${PC}"
echo "Task $i: ${NAMES[$c]}, setting M$k: ${FLAGS[*]}"

"$BIN" -d "$DATA/$FILE" -s "${SEATS[$c]}" -displayname "${NAMES[$c]}" \
    -pc "$PC" -g 0.01 -agap 0 -limit "$LIMIT" "${FLAGS[@]}" \
    -threads "$SLURM_CPUS_PER_TASK" \
    -orders "orders_${TAG}.txt" \
    -log "log_${TAG}_cpp.log" \
    | tail -n 1 | sed "s/^/M${k}, /" > "summary_memablation_${TAG}.csv"
