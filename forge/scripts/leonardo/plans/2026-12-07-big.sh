#!/bin/bash
# OPD from large teachers with the student's tokenizer (PI, 2026-12-07: "every
# trial with large teachers too"). The recipe's OPD so far had the student's
# own start as teacher (r2l for the 8B): it gives back the way of answering
# the knowledge stage costs, and teaches nothing the student did not know.
# A larger teacher of the same family can do both. Only the teacher changes,
# so each lane compares with the OPD it replaces:
#
#   8B  r2l-k850-g1 (the candidate before its OPD)  teachers Ministral-3-14B,
#       Mistral-Small-3.2-24B (Ministral 3's tokenizer; opd.py's check)
#   4B  jpn17-k1150-g1 (the 4B before its OPD)      teacher Qwen3.8-27B
#   30B after A1, with Qwen3-32B (Qwen3's tokenizer): not in this plan yet
#
# Two seeds each, 200 steps as the candidate's, then packaging and exams.
#
#   cd $WORK/eullm && git pull -q && bash forge/scripts/leonardo/plans/2026-12-07-big.sh
#
# Run from the login node: the teachers missing from $WORK/models (the scratch
# is 83% full) are downloaded in the background, and the plan runs again by
# itself when they are there.
# Idempotent: run again, it queues only what is missing.
cd "$WORK/eullm" || exit 1
source forge/scripts/leonardo/lanes.sh && type stale_round >/dev/null && echo "lanes ok" || exit 1
MD=$WORK/models
declare -A REPO=([m14]=mistralai/Ministral-3-14B-Instruct-2512 [m24]=mistralai/Mistral-Small-3.2-24B-Instruct-2506 \
                 [q38]=Qwen/Qwen3.8-27B)
dl=""
for k in m14 m24 q38; do
    d=$MD/${REPO[$k]#*/}
    [ -f "$d/config.json" ] || dl="$dl hf download ${REPO[$k]} --local-dir $d &&"
done
# the 8B lanes: Ministral-3-14B on one GPU, Mistral-Small-3.2-24B (48 GB) over two
for t in "m14:--gres=gpu:2 --cpus-per-task=16 --mem=240G" "m24:--gres=gpu:3 --cpus-per-task=24 --mem=340G"; do
    k=${t%%:*}; sb=${t#*:}; d=$MD/${REPO[$k]#*/}
    [ -f "$d/config.json" ] || continue
    for sd in 0 1; do
        m=r2l-k850-g1-opd$k; [ "$sd" = 0 ] || m=$m-s$sd
        OPD_SBATCH=$sb opd "$m" "$G/r2l-k850-g1/merged" "$d" "--steps 200 --seed $sd" "" | sed "s/^/$m: packaging /"
    done
done
# the 4B lane: Qwen3.8-27B (54 GB) over two GPUs
d=$MD/${REPO[q38]#*/}
if [ -f "$d/config.json" ]; then
    for sd in 0 1; do
        m=jpn17-k1150-g1-opdq38; [ "$sd" = 0 ] || m=$m-s$sd
        OPD_SBATCH="--gres=gpu:3 --cpus-per-task=24 --mem=340G" \
            opd "$m" "$G/jpn17-k1150-g1/merged" "$d" "--steps 200 --seed $sd" "" | sed "s/^/$m: packaging /"
    done
fi
# what is missing is downloaded in the background from the login node, and
# this plan runs again by itself when the downloads end (nothing to time)
if [ -n "$dl" ] && [ -z "${BIG_NO_DL:-}" ]; then
    mkdir -p "$MD"
    nohup bash -c "cd $WORK/eullm &&$dl BIG_NO_DL=1 bash $0" > "$MD/big-teachers-download.log" 2>&1 &
    echo "== downloading the missing teachers in the background (pid $!); this plan runs again by itself after: $MD/big-teachers-download.log"
fi
squeue --me -h -o "%j" | sed "s/-[0-9]*$//" | grep -E "opdm1|opdm2|opdq38" | sort | uniq -c
