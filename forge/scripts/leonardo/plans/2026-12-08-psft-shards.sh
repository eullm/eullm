#!/bin/bash
# The reasoning pairs, faster (2026-12-08): the questions A and C have left
# (1,648 each) split over three chains apiece instead of one, so the pairs
# are ready when the CPT of the 8B and the 14B ends, and six 3-GPU jobs fill
# the GPUs the queue gives (15 were running). practical_sft.py --shard K/3
# keeps the questions of shard K; --done-from skips what the single chains
# already did. The single chains are cancelled first, so no question is
# asked twice; each shard writes its own pairs and log
# (pratica-sft-<x>-s<K>.jsonl), read together by the SFT.
#
#   cd $WORK/eullm && git pull -q && bash forge/scripts/leonardo/plans/2026-12-08-psft-shards.sh
#
# Idempotent: a shard queued already is not sent again.
cd "$WORK/eullm" || exit 1
source forge/scripts/leonardo/lanes.sh && echo "lanes ok" || exit 1
RD=$WORK/eullm_runs/reasoning
GM=$F/models/gemma-4-31b-gguf/gemma-4-31B-it-Q8_0.gguf
[ -s "$GM" ] || { echo "!! no Gemma 4 31B GGUF at $GM"; exit 1; }
for x in a c; do
    if queued "eullm-psft-$x"; then
        scancel -n "eullm-psft-$x" && echo "psft-$x: the single chain cancelled"
    fi
done
shard() {  # set prompts links
    local x=$1 p=$2 links=$3 k
    [ -s "$p" ] || { echo "!! psft-$x: no prompts at $p"; return 1; }
    for k in 0 1 2; do
        if queued "eullm-psft-$x-s$k"; then echo "psft-$x-s$k: queued already"; continue; fi
        PS_PROMPTS=$p PS_OUT=$RD/pratica-sft-$x-s$k.jsonl PS_TEACHER=$GM \
        PS_ARGS="--shard $k/3 --done-from $RD/pratica-sft-$x.log.jsonl" \
            bash "$L/submit_chain.sh" "$L/sbatch_practical_sft.slurm" "$links" -J "eullm-psft-$x-s$k" | tail -1
    done
}
shard a "$G/prompts-practical.jsonl" 5
shard c "$RD/prompts-practical-g31-s2.jsonl" 5
squeue --me -h -o "%j %T" | grep -E "psft" | sort | uniq -c
