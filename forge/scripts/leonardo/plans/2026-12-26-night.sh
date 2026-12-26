#!/bin/bash
# 26 December 2026, night: three lines on the 14B, on the questions left open
# by the held-out exam of 23-12 (on the practical held-out the CPT 14B after
# its OPD answered 47 of 70, seed 0, and 44, seed 1, where r2l answered 48 and
# the 8B candidate 41).
#
#   cd $WORK/eullm && git pull -q && bash forge/scripts/leonardo/plans/2026-12-26-night.sh
#
# 1  the soup of the 14B's two OPD seeds again (plans/2026-12-24-soup.sh: its
#    averaging ran out of the serial partition's memory on 23-12 and now
#    takes a GPU node's);
# 2  a third seed of the OPD on the same CPT 14B (cpt-m14-k10-opd200s2): two
#    seeds of the recipe gave 88 and 85 on the practical exam, 47 and 44 on
#    its held-out; a third tells how far apart seeds fall before one is
#    chosen;
# 3  a second CPT of the 14B, seed 1 (cpt-m14-k10-s1: the corpus D10, four
#    epochs, two nodes of three GPUs a link, as the first), then the OPD on
#    it, its packaging and exams: how much the CPT itself varies. Queued in
#    one go from the corpus to the GGUF and the exams, it is also the timed
#    cycle of the recipe without intervention the project promised (C5, P1);
#    its jobs' start and end times (sacct) are the record.
#
# The exams of every model are the round's (devbig with and without the
# note, practical, traps, case law) and the closed book.
# Idempotent: run again, it queues only what is missing.
cd "$WORK/eullm" || exit 1
source forge/scripts/leonardo/lanes.sh && type opd baseline >/dev/null && echo "lanes ok" || exit 1
sinfo -p lrd_all_serial -h -o %t 2>/dev/null | grep -qE "^(idle|mix|alloc)-?$" || export SERIAL_LIMIT=0

G1="--gres=gpu:1 --cpus-per-task=8 --mem=120G"
G2="--gres=gpu:2 --cpus-per-task=16 --mem=240G"
CR=$WORK/eullm_runs/cpt
CS=$CR/m14-k10/merged
M14=$WORK/models/Ministral-3-14B-Instruct-2512
RP=$WORK/eullm_runs/memory-replay/openbook-v06.text.jsonl
D10="$CL/v3s/program.jsonl $CL/v3s/rewrites*.jsonl $CL/gemma-ok/rewrites-*.jsonl $CL/gemma2-ok/rewrites-*.jsonl $CL/gemma3-ok/rewrites-*.jsonl $CL/gemma4-ok/rewrites-*.jsonl"
# shellcheck disable=SC2086
D10=$(ls $D10 2>/dev/null | tr "\n" " ")
[ -n "$D10" ] && [ -s "$RP" ] || { echo "!! corpus D10 or replay file missing"; exit 1; }
[ -e "$M14/config.json" ] || { echo "!! no Ministral-3-14B at $M14"; exit 1; }
[ -e "$CS/config.json" ] || { echo "!! no CPT 14B at $CS"; exit 1; }
[ -e "$R/config.json" ] || { echo "!! no r2l at $R (the OPD's teacher)"; exit 1; }

# 1. the 14B's soup
bash forge/scripts/leonardo/plans/2026-12-24-soup.sh | grep -v "^lanes ok" || echo "!! the soup plan stopped: see above"

# 2. the third seed of the OPD on the CPT 14B
echo "cpt-m14-k10-opd200s2: packaging $(OPD_LINKS=3 PKG_SBATCH="-p boost_usr_prod $G1" CB_SBATCH="$G2" \
    opd cpt-m14-k10-opd200s2 "$CS" "$R" "--steps 200 --seed 2" "")"

# 3. the second CPT of the 14B, then its OPD
n=m14-k10-s1
if queued "eullm-cpt-$n"; then
    last=$(squeue --me -h -n "eullm-cpt-$n" -o %i | sort -n | tail -1)
elif [ -e "$CR/$n/DONE" ]; then
    last=""
else
    mkdir -p "$CR/$n"
    # the 14B stops at 90 minutes, as its first CPT did: a link killed at its
    # wall time while saving left a checkpoint the next could not resume
    last=$(CPT_MODEL=$M14 CPT_OUT=$CR/$n CPT_DATA="$D10" CPT_REPLAY=$RP \
        CPT_ARGS="--epochs 4 --lr 1e-5 --seed 1 --stop-after 5400" \
        bash "$L/submit_chain.sh" "$L/sbatch_cpt_full.slurm" 16 -N 2 -J "eullm-cpt-$n" |
        awk '/submitted/{id=$3} END{print id}')
fi
echo "cpt-$n: last link ${last:-done}"
echo "cpt-$n-opd200: packaging $(OPD_LINKS=3 PKG_SBATCH="-p boost_usr_prod $G1" CB_SBATCH="$G2" \
    opd "cpt-$n-opd200" "$CR/$n/merged" "$R" "--steps 200" "$last")"

sleep 5
squeue --me -h -o "%j %T %D" | sed "s/-[0-9]* / /" | sort | uniq -c
