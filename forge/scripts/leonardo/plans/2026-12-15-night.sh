#!/bin/bash
# The night of 15-16 December 2026: the two fixes of the CPT 8B, on the CPT 14B.
#
#   cd $WORK/eullm && git pull -q && bash forge/scripts/leonardo/plans/2026-12-15-night.sh
#
# 200 OPD steps toward r2l from the CPT 14B (cpt-m14-k10-opd200, seeds 0
# and 1) gave the best practical exam yet, 88 and 85 of 145 against the
# candidate's 82, with devbig 441 and 449 of 472 (451) and traps 13 and 9 of
# 36 (11). On the CPT 8B two changes to the same OPD were run last night
# (experiments log, section 42): absent-article prompts (opd200nx: devbig
# 442 and 448, practical 77 and 74, traps 12 and 4) and the candidate's
# GRPO round before it (g1-opd200: devbig 448 and 445, practical 74 and 78,
# traps 13 and 9). Both on the 14B tonight, two seeds each:
#
# 1  nx: the 14B OPD with the 8B lane's prompts as they are (P0 and the
#    absent-article rows, sbatch_nx_prompts.slurm's output): text, the same
#    vocabulary, so the change from cpt-m14-k10-opd200 is the prompts alone.
# 2  g1: one GRPO round of 750 steps with the judge as reward from the CPT
#    14B, then the OPD with its original prompts, seeds 0 and 1. A 14B is
#    slower than the 8B, which took five links: nine, and a link that finds
#    the adapter saved exits at once.
#
# Two GPUs for an OPD link (student and teacher), three for a GRPO link,
# packaging on one GPU and the closed book on two, as for the other 14Bs;
# the knowledge probe behind each pair. Lane 1 ends in the night, lane 2
# tomorrow afternoon at the earliest.
# Idempotent: run again, it queues only what is missing.
cd "$WORK/eullm" || exit 1
source forge/scripts/leonardo/lanes.sh && type grpo opd probe >/dev/null && echo "lanes ok" || exit 1
sinfo -p lrd_all_serial -h -o %t 2>/dev/null | grep -qE "^(idle|mix|alloc)-?$" || export SERIAL_LIMIT=0
G1="--gres=gpu:1 --cpus-per-task=8 --mem=120G"
G2="--gres=gpu:2 --cpus-per-task=16 --mem=240G"
export PKG_SBATCH="-p boost_usr_prod $G1" CB_SBATCH="$G2"

CS=$WORK/eullm_runs/cpt/m14-k10/merged
P7=$G/prompts-r2q-steps-8b-p7.jsonl
NXP=$G/cpt-r2l-k10-opd200nx/prompts.jsonl
NOTE="Nota riservata, che chi fa la domanda non vede"
[ -e "$CS/config.json" ] || { echo "!! no CPT 14B at $CS"; exit 1; }
if grep -q "_scale_inv" "$CS"/*.index.json 2>/dev/null; then
    echo "!! $CS has FP8 scales: plans/2026-12-13-cpt14-resave.sh first"; exit 1
fi
[ -e "$R/config.json" ] || { echo "!! no OPD teacher at $R"; exit 1; }
[ -s "$P7" ] || { echo "!! no GRPO prompts at $P7"; exit 1; }
grep -q "$NOTE" "$NXP" 2>/dev/null || { echo "!! no absent-article rows in $NXP"; exit 1; }

# 1. nx: each lane holds the 8B lane's prompts before opd() looks for them
M0=cpt-m14-k10-opd200nx; M1=cpt-m14-k10-opd200nxs1
for n in "$M0|--steps 200" "$M1|--steps 200 --seed 1"; do
    IFS="|" read -r m args <<< "$n"
    mkdir -p "$G/$m"
    [ -s "$G/$m/prompts.jsonl" ] || cp "$NXP" "$G/$m/prompts.jsonl"
    echo "$m: $(grep -c "$NOTE" "$G/$m/prompts.jsonl") absent-article rows of $(wc -l < "$G/$m/prompts.jsonl"), packaging $(OPD_LINKS=3 opd "$m" "$CS" "$R" "$args" "")"
done
probe eullm-knowledge-probe-nx14 cpt14-opd200nxs1 \
    cpt14-opd200nx=$M0 cpt14-opd200nxs1=$M1

# 2. g1, then the OPD behind its packaging
N=cpt-m14-k10-g1
p=$(grpo "$N" "$CS" 9 "$P7" "") || exit 1
echo "$N: GRPO round, packaging ${p:-done}"
[ -e "$G/$N/merged/config.json" ] && p=""
for n in "$N-opd200|--steps 200" "$N-opd200s1|--steps 200 --seed 1"; do
    IFS="|" read -r m args <<< "$n"
    echo "$m: packaging $(OPD_LINKS=3 opd "$m" "$G/$N/merged" "$R" "$args" "$p")"
done
probe eullm-knowledge-probe-cpt14-g1 cpt14-g1-opd200s1 \
    cpt14-g1=$N cpt14-g1-opd200=$N-opd200 cpt14-g1-opd200s1=$N-opd200s1

sleep 5; squeue --me -h -o "%j" | sed "s/-[0-9]*$//" | grep -E "m14-k10-(opd200nx|g1)|probe-(nx14|cpt14-g1)" | sort | uniq -c
