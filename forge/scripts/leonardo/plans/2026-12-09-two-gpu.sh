#!/bin/bash
# The new questions of seeds 5 and 6 and the reasoning pairs behind them,
# moved to two GPUs (2026-12-09).
#
#   cd $WORK/eullm && git pull -q && bash forge/scripts/leonardo/plans/2026-12-09-two-gpu.sh
#
# That day 1- and 2-GPU jobs started within half an hour and no 3-GPU one did.
# pp-g31-s5 and -s6 (the questions, one 3-GPU job each) waited on Priority,
# and the 24 pair chains of lanes f and g (4 links each, behind them) with
# them. The questions could not simply be moved to two GPUs: they took 54
# minutes on three (two teachers), would take about 110 of a link's 120 on
# two (one teacher), and the file was written only at the end. Since then
# make_practical_prompts.py writes each group as it comes and resumes, so
# the questions are a chain of two 2-GPU links that loses nothing at the
# wall time; and the pairs, one teacher instead of two, are split in six
# shards instead of three, so that a chain of 4 links does what it did.
#
# What it does, for each of lanes f (seed 5) and g (seed 6):
#   * nothing if one of its jobs is running, or pairs of it are written;
#   * cancels the waiting 3-shard pair chains (psft-<x>-s0..2), none started;
#   * cancels the waiting 3-GPU questions job (pp-g31-s<seed>), not started;
# then runs plans/2026-12-09-rsft.sh again, which queues what is missing: the
# questions as a 2-link chain and six pair chains behind each. Everything
# else that plan queues is queued already and is left as it is.
#
# Idempotent: run twice, the second run cancels nothing and queues nothing.
cd "$WORK/eullm" || exit 1
source forge/scripts/leonardo/lanes.sh && type package >/dev/null && echo "lanes ok" || exit 1
grep -q "stop-after" forge/scripts/make_practical_prompts.py ||
    { echo "!! git pull first: make_practical_prompts.py does not resume"; exit 1; }
grep -q "psft f 5 6" forge/scripts/leonardo/plans/2026-12-09-rsft.sh ||
    { echo "!! git pull first: the rsft plan still has three shards"; exit 1; }
RD=$WORK/eullm_runs/reasoning

gone() {  # job ids: wait until squeue no longer lists them (at most 60 s)
    local t
    for t in $(seq 1 12); do
        # shellcheck disable=SC2086
        [ -z "$(squeue --me -h -j "$(echo $* | tr " " ",")" -t PD,R -o %i 2>/dev/null)" ] && return 0
        sleep 5
    done
    echo "!! still listed after 60 s: $*"
    return 1
}

for xs in f:5 g:6; do
    x=${xs%%:*}; s=${xs#*:}
    if squeue --me -h -t R,CG -o %j | grep -qE "^eullm-(pp-g31-s$s|psft-$x-s[0-9]+)$"; then
        echo "$x: a job of it is running: left as it is"; continue
    fi
    if [ -n "$(find "$RD" -maxdepth 1 -name "pratica-sft-$x-s*.jsonl" -size +0 2>/dev/null)" ]; then
        echo "$x: pairs written already: left as it is"; continue
    fi
    ids=""
    if queued "eullm-psft-$x-s5"; then
        echo "$x: six shards queued already"
    else
        ids=$(squeue --me -h -t PD -o "%i %j" | awk -v x="$x" '$2 ~ "^eullm-psft-" x "-s[0-2]$" {print $1}' | tr "\n" " ")
    fi
    pp=$(squeue --me -h -t PD -o "%i %j %b" |
         awk -v n="eullm-pp-g31-s$s" '$2 == n && $3 ~ /gpu:3/ {print $1}' | tr "\n" " ")
    # shellcheck disable=SC2086
    if [ -n "$(echo $ids $pp)" ]; then
        scancel $ids $pp || { echo "!! $x: scancel failed"; exit 1; }
        echo "$x: cancelled $(echo $ids | wc -w) waiting pair jobs (3 shards) and $(echo $pp | wc -w) 3-GPU questions job"
        gone $ids $pp || exit 1
    fi
done

bash forge/scripts/leonardo/plans/2026-12-09-rsft.sh
echo "questions and pairs of seeds 5 and 6:"
squeue --me -h -o "%j %b %T" | grep -E "^eullm-(pp-g31-s[56]|psft-[fg]-s[0-9]+) " | sort | uniq -c
