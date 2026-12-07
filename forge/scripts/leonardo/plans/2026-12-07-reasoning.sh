#!/bin/bash
# The reasoning data (PI, 2026-12-07: a model "that reasons like a lawyer or a
# judge"). Practical questions solved in four steps by Gemma 4 31B, the
# corpus's teacher (7% of its cases flagged against 20-47% for the 3B-active
# teachers), kept only when the judge of the exams and GRPO grades them
# correct (practical_sft.py). The pairs then train the chosen 8B/14B.
#
#   cd $WORK/eullm && git pull -q && bash forge/scripts/leonardo/plans/2026-12-07-reasoning.sh
#
# A  the practical prompts we have (grpo/prompts-practical.jsonl, written by
#    Qwen3.6-27B in October): four links, which also measure how many answers
#    the judge keeps
# B  new practical questions written by Gemma 4 31B, 300 groups a code, a
#    new seed (other groups of articles than A's); every exam's articles
#    left out, as make_practical_prompts.py does
# C  B's questions solved like A's, behind B
#
# Idempotent: what is queued or written is not sent again.
cd "$WORK/eullm" || exit 1
source forge/scripts/leonardo/lanes.sh && echo "lanes ok" || exit 1
RD=$WORK/eullm_runs/reasoning; mkdir -p "$RD"
GM=$F/models/gemma-4-31b-gguf/gemma-4-31B-it-Q8_0.gguf
[ -s "$GM" ] || { echo "!! no Gemma 4 31B GGUF at $GM"; exit 1; }
PA=$G/prompts-practical.jsonl
if [ -s "$PA" ] && ! queued eullm-psft-a; then
    PS_PROMPTS=$PA PS_OUT=$RD/pratica-sft-a.jsonl PS_TEACHER=$GM \
        bash "$L/submit_chain.sh" "$L/sbatch_practical_sft.slurm" 4 -J eullm-psft-a | tail -1
fi
PB=$RD/prompts-practical-g31-s2.jsonl
b=""
if [ ! -s "$PB" ]; then
    if queued eullm-pp-g31; then b=$(squeue --me -h -n eullm-pp-g31 -o %i | tail -1)
    else
        b=$(PP_TEACHER=$GM PP_OUT=$PB PP_ARGS="--per-code 300 --seed 2" \
            sbatch --parsable -J eullm-pp-g31 "$L/sbatch_practical_prompts.slurm")
    fi
    echo "B, new questions: $b"
fi
if ! queued eullm-psft-c; then
    PS_PROMPTS=$PB PS_OUT=$RD/pratica-sft-c.jsonl PS_TEACHER=$GM \
        bash "$L/submit_chain.sh" ${b:+--after $b} "$L/sbatch_practical_sft.slurm" 10 -J eullm-psft-c | tail -1
fi
squeue --me -h -o "%j" | sed "s/-[0-9]*$//" | grep -E "psft|pp-g31" | sort | uniq -c
