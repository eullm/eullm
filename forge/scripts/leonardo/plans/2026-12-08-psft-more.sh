#!/bin/bash
# More reasoning pairs (2026-12-08, evening). A and C were finished already:
# their prompt files hold 552 and 1,263 practical questions (the rest are
# the judge prompts mixed in first), all asked, 1,093 pairs kept. The six
# shard chains of 2026-12-08-psft-shards.sh would only find nothing to do,
# and are cancelled here. Instead: new practical questions written by Gemma
# 4 31B with two new seeds (3 and 4, other groups of articles than seed 2,
# exam articles left out as make_practical_prompts.py does), each solved by
# three shard chains behind it (practical_sft.py --shard K/3).
#
#   cd $WORK/eullm && git pull -q && bash forge/scripts/leonardo/plans/2026-12-08-psft-more.sh
#
# Idempotent: what is queued or written is not sent again.
cd "$WORK/eullm" || exit 1
source forge/scripts/leonardo/lanes.sh && echo "lanes ok" || exit 1
RD=$WORK/eullm_runs/reasoning
GM=$F/models/gemma-4-31b-gguf/gemma-4-31B-it-Q8_0.gguf
[ -s "$GM" ] || { echo "!! no Gemma 4 31B GGUF at $GM"; exit 1; }
for x in a c; do
    for k in 0 1 2; do
        queued "eullm-psft-$x-s$k" && scancel -n "eullm-psft-$x-s$k" && echo "psft-$x-s$k: cancelled, nothing left to do"
    done
done
more() {  # set seed
    local x=$1 seed=$2 p pp="" k
    p=$RD/prompts-practical-g31-s$seed.jsonl
    if [ ! -s "$p" ]; then
        if queued "eullm-pp-g31-s$seed"; then pp=$(squeue --me -h -n "eullm-pp-g31-s$seed" -o %i | tail -1)
        else
            pp=$(PP_TEACHER=$GM PP_OUT=$p PP_ARGS="--per-code 300 --seed $seed" \
                sbatch --parsable -J "eullm-pp-g31-s$seed" "$L/sbatch_practical_prompts.slurm")
        fi
        echo "psft-$x: new questions, seed $seed, job $pp"
    fi
    for k in 0 1 2; do
        if queued "eullm-psft-$x-s$k"; then echo "psft-$x-s$k: queued already"; continue; fi
        PS_PROMPTS=$p PS_OUT=$RD/pratica-sft-$x-s$k.jsonl PS_TEACHER=$GM PS_ARGS="--shard $k/3" \
            bash "$L/submit_chain.sh" ${pp:+--after $pp} "$L/sbatch_practical_sft.slurm" 4 \
            -J "eullm-psft-$x-s$k" | tail -1
    done
}
more d 3
more e 4
squeue --me -h -o "%j %T" | grep -E "psft|pp-g31" | sort | uniq -c
