#!/bin/bash
# Sunday 2026-12-06: the 8B lanes have all ended; what is left in the queue is
# the 30B's knowledge (three variants, ~6-14 hours left; k11-q30 ~32 hours).
#
#   cd $WORK/eullm && git pull -q && bash forge/scripts/leonardo/plans/2026-12-06.sh
#
# 1  the Qwen4-35B-A3B teacher pilot, which did not start: the download ended
#    after the llama.cpp build, and sbatch refused afterok on a job Slurm had
#    already forgotten ("Job dependency problem"); the build is there
#    (build-cuda sees the GPU), so it is submitted with no dependency
# 2  each 30B knowledge run packaged once its chain ends, like q30-k10: the
#    adapter at scale 0.5 merged and quantized on a GPU node, then the
#    round's exams from the GGUF and the closed book on two GPUs, so the
#    three variants and k11 are compared on the same exams as q30-k10
#
# Idempotent: run again, it queues only what is missing.
cd "$WORK/eullm" || exit 1
source forge/scripts/leonardo/lanes.sh && type stale_round >/dev/null && echo "lanes ok" || exit 1

# 1. il pilota di Qwen4 come teacher
Q4=/leonardo_scratch/fast/AIFAC_F02_1400/gguf/qwen4-35b-a3b/Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf
PQ=$WORK/eullm_runs/memory/pilot-qwen4
if queued eullm-pilot-qwen4; then
    echo "pilot-qwen4: queued already"
elif [ -s "$PQ/rewrites.jsonl" ] && [ "$(wc -l < "$PQ/rewrites.jsonl")" -ge 300 ]; then
    echo "pilot-qwen4: written already ($(wc -l < "$PQ/rewrites.jsonl") rows)"
elif [ ! -s "$Q4" ] || [ ! -x "$WORK/llama.cpp-latest/build-cuda/bin/llama-server" ]; then
    echo "!! pilot-qwen4: no GGUF at $Q4 or no llama-server in llama.cpp-latest"
else
    LCPP_DIR=$WORK/llama.cpp-latest LR_TEACHER=$Q4 LR_OUT=$PQ/rewrites.jsonl \
    LR_ARGS="--styles caso,spiegazione --limit 200 --teacher qwen4-35b --parallel 16 --ctx 3072" \
        sbatch --gres=gpu:1 --cpus-per-task=8 --mem=120G -J eullm-pilot-qwen4 "$L/sbatch_law_rewrites.slurm"
fi

# 2. ogni conoscenza del 30B impacchettata quando la sua catena finisce
M=$(find "$F/models" -maxdepth 5 -name config.json -ipath "*30b-a3b-instruct-2507*" 2>/dev/null |
    grep -v -e eullm_runs -e checkpoint | head -1)
M=${M%/config.json}
[ -f "$M/config.json" ] || { echo "!! no Qwen3-30B-A3B-Instruct-2507 weights"; exit 1; }
for k in k10-q30-r64 k10-q30-lr2 k10-q30-s1 k11-q30; do
    case $k in k11-q30) n=q30-k11 ;; *) n=q30-k10-${k#k10-q30-} ;; esac
    stale_round "$n"
    grep -q "merge + GGUF" "$G/$n/round.txt" 2>/dev/null && { echo "$n: packaged or queued already"; continue; }
    last=$(squeue --me -h -n "eullm-$k" -o %i | sort -n | tail -1)
    [ -n "$last" ] || [ -e "$A/$k/DONE" ] || { echo "!! $k: neither queued nor done, not packaged"; continue; }
    s=$(scale_job "$n" "$A/$k/adapter" 0.5 "$last")
    [ -n "$s" ] || { echo "!! $n: the scaling job was not submitted"; continue; }
    NO_CDS=1 PKG_SBATCH="-p boost_usr_prod --gres=gpu:1 -c 8 --mem=120G" \
    CB_SBATCH="--gres=gpu:2 --cpus-per-task=16 --mem=240G" package "$n" "$M" "$s" | sed "s/^/$n: packaging /"
done
squeue --me -h -o "%j" | sed "s/-[0-9]*$//" | grep -E "pilot|q30" | sort | uniq -c
