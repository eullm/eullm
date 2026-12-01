#!/bin/bash
# a + b, decided by the PI on the evening of 2026-12-01, so that the Fast
# Lane's hours go to work as large as the plan meant (A3's 7,000 hours fell
# with A2-mini's gate on 11-08 and nothing of that size replaced them):
#
#   cd $WORK/eullm && git pull -q && bash forge/scripts/leonardo/plans/2026-12-01-30b.sh
#
# a  the first step of the recipe on a larger student: the knowledge LoRA
#    (ngram_train.py --mode lora) on Qwen3-30B-A3B-Instruct-2507, the A1
#    backbone, on the clean corpus D10 of the 12-02 plan; three GPUs a link
#    (the bf16 MoE, 61 GB, spread over them), the closed book at scales 0.5
#    and 1.0 behind it on two GPUs. GRPO and OPD on the 30B come after,
#    once this has answered.
# b  B0: the all-reduce bandwidth on 1, 2, 4 and 8 whole nodes, the first
#    measure of the multi-node line (submitted in the evening, they start in
#    the morning).
#
# Idempotent like every plan: run again, it queues only what is missing.
cd "$WORK/eullm" || exit 1
source forge/scripts/leonardo/lanes.sh && type knowledge >/dev/null && echo "lanes ok" || exit 1
# Q30=<dir with config.json> names the weights; else they are looked for,
# a plain directory or a Hugging Face cache (models--Qwen--.../snapshots/<hash>)
M=${Q30:-}
[ -n "$M" ] || M=$(find "$F/models" "$WORK/models" "$F/hf" "$WORK/hf" "$F/huggingface" "$WORK/huggingface" \
    -maxdepth 5 -name config.json -ipath "*30b-a3b-instruct-2507*" 2>/dev/null | grep -v -e eullm_runs -e checkpoint | head -1)
M=${M%/config.json}
[ -f "$M/config.json" ] || { echo "!! no Qwen3-30B-A3B-Instruct-2507 weights found: Q30=<dir> names them"; exit 1; }
echo "base: $M"
D10="$CL/v3s/program.jsonl $CL/v3s/rewrites*.jsonl $CL/gemma-ok/rewrites-*.jsonl $CL/gemma2-ok/rewrites-*.jsonl $CL/gemma3-ok/rewrites-*.jsonl $CL/gemma4-ok/rewrites-*.jsonl"
# shellcheck disable=SC2086
ls $D10 >/dev/null || { echo "!! the clean corpus is not all there"; exit 1; }

# a. la conoscenza sul 30B-A3B: 3 GPU a anello, esami su 2 GPU
KN_SBATCH="--gres=gpu:3 --cpus-per-task=24 --mem=340G" \
KN_EXAM_SBATCH="--gres=gpu:2 --cpus-per-task=16 --mem=240G" \
    knowledge k10-q30 "$M" 30 "$D10" "--epochs 3 --lr 1e-4 --lora-rank 16" | sed "s/^/k10-q30: last link /"

# b. B0: all-reduce su 1, 2, 4 e 8 nodi interi
for n in 1 2 4 8; do
    queued "eullm-allreduce-$n" && continue
    grep -q "\"nodes\": $n," "$WORK/eullm_runs/lineB/allreduce.jsonl" 2>/dev/null && continue
    sbatch -N "$n" -J "eullm-allreduce-$n" "$L/sbatch_allreduce_bench.slurm"
done
squeue --me -h -o "%j %t %D %b" | grep -E "k10-q30|allreduce" | sort | uniq -c
