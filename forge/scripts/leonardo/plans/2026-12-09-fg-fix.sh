#!/bin/bash
# Lanes f and g of the reasoning pairs (seeds 5 and 6), put right (2026-12-09).
#
#   cd $WORK/eullm && git pull -q && bash forge/scripts/leonardo/plans/2026-12-09-fg-fix.sh
#
# The questions of seeds 5 and 6 started on three GPUs before
# plans/2026-12-09-two-gpu.sh ran, so that plan left lanes f and g alone, as
# meant; but the rsft plan it ran after it, told to give them six shards,
# found shards 0-2 queued and queued shards 3-5 as well. Shard K of 6 holds
# questions of shard K-3 of 3 (crc32 % 6 = 3, 4, 5 is crc32 % 3 = 0, 1, 2),
# so shards 3-5 would have asked every question a second time. They wait on
# the questions (afterok), so none has started. This:
#   1. cancels the waiting psft-f-s3..s5 and psft-g-s3..s5 (24 jobs);
#   2. gives each of the six 3-shard chains (psft-f-s0..2, psft-g-s0..2) four
#      more links behind its last (afterany): on two GPUs one teacher writes
#      half as many pairs an hour as two did, and seeds 3 and 4 needed their
#      four 3-GPU links. A link with nothing left exits at once
#      (practical_sft.py: "0 to do").
# Idempotent: a marker per chain, $RD/.psft-<lane>-s<k>-8links.
cd "$WORK/eullm" || exit 1
source forge/scripts/leonardo/lanes.sh && type package >/dev/null && echo "lanes ok" || exit 1
RD=$WORK/eullm_runs/reasoning
GM=$F/models/gemma-4-31b-gguf/gemma-4-31B-it-Q8_0.gguf
[ -s "$GM" ] || { echo "!! no Gemma 4 31B GGUF at $GM"; exit 1; }

# 1. the duplicate shards, if still waiting
dup=$(squeue --me -h -t PD -o "%i %j" | awk '$2 ~ /^eullm-psft-[fg]-s[3-5]$/ {print $1}' | tr "\n" " ")
run=$(squeue --me -h -t R,CG -o %j | grep -cE "^eullm-psft-[fg]-s[3-5]$")
[ "$run" = 0 ] || echo "!! $run duplicate shard job(s) RUNNING: send this output"
# shellcheck disable=SC2086
if [ -n "$(echo $dup)" ]; then
    scancel $dup && echo "cancelled $(echo $dup | wc -w) waiting jobs of shards 3-5 (duplicates of shards 0-2)"
else
    echo "no duplicate shard waiting"
fi

# 2. four more links behind each 3-shard chain, once
for x in f g; do
    case $x in f) seed=5 ;; g) seed=6 ;; esac
    p=$RD/prompts-practical-g31-s$seed.jsonl
    for k in 0 1 2; do
        m=$RD/.psft-$x-s$k-8links
        if [ -e "$m" ]; then echo "psft-$x-s$k: extended already"; continue; fi
        last=$(squeue --me -h -n "eullm-psft-$x-s$k" -o %i | sort -n | tail -1)
        if [ -z "$last" ]; then echo "!! psft-$x-s$k: not queued: not extended"; continue; fi
        PS_PROMPTS=$p PS_OUT=$RD/pratica-sft-$x-s$k.jsonl PS_TEACHER=$GM PS_ARGS="--shard $k/3" \
            bash "$L/submit_chain.sh" --after-any "$last" "$L/sbatch_practical_sft.slurm" 4 \
            -J "eullm-psft-$x-s$k" | grep submitted | tail -1 &&
            touch "$m" && echo "psft-$x-s$k: 4 more links after $last"
    done
done
echo "pair chains of seeds 5 and 6:"
squeue --me -h -o "%j %b %T" | grep -E "^eullm-(pp-g31-s[56]|psft-[fg]-s[0-9]+) " | sort | uniq -c
