#!/bin/bash
# A1 of the Fast Lane on the 30B, for the night of 2026-12-06: the open-book
# SFT (stage3_sft.py, the recipe that took the 8B from 80.9 to 84.6, pairs
# openbook-v06) on Qwen3-30B-A3B-Instruct-2507, the step the 30B lacks.
# After the knowledge LoRA alone it loses 7:37 to r2l on devbig, and OPD
# with r2l teaching is refused (another tokenizer), so the open book is
# taught it directly. fine_tune_identity loads the model with
# device_map="auto": three GPUs a link, the bf16 MoE spread over them.
#
#   cd $WORK/eullm && git pull -q && V06=<openbook-v06 pairs> bash forge/scripts/leonardo/plans/2026-12-06-a1.sh
#
# Two learning rates side by side (2e-4, the recipe's; 1e-4), rank 16 (the
# experts are fused tensors: rank 32 doubles an adapter already larger than
# the 8B's), --no-format-tokens (an instruct model has its chat format).
# Each is packaged on a GPU node and sits the round's exams and the closed
# book, as q30-k10 did.
#
# Idempotent: run again, it queues only what is missing.
cd "$WORK/eullm" || exit 1
source forge/scripts/leonardo/lanes.sh && type stale_round >/dev/null && echo "lanes ok" || exit 1
M=$(find "$F/models" -maxdepth 5 -name config.json -ipath "*30b-a3b-instruct-2507*" 2>/dev/null |
    grep -v -e eullm_runs -e checkpoint | head -1)
M=${M%/config.json}
[ -f "$M/config.json" ] || { echo "!! no Qwen3-30B-A3B-Instruct-2507 weights"; exit 1; }
if [ -z "${V06:-}" ]; then   # the one file called openbook-v06, when there is exactly one
    c=$(find "$WORK/eullm_runs" -maxdepth 3 -name "*openbook-v06*.jsonl" 2>/dev/null | grep -v -e rejects -e graded)
    [ "$(printf "%s\n" "$c" | grep -c .)" = 1 ] && V06=$c
fi
if [ ! -s "${V06:-}" ]; then
    echo "!! V06=<the openbook-v06 pairs file> names them; files that may be it:"
    find "$WORK/eullm_runs" -maxdepth 3 -name "*v06*.jsonl" 2>/dev/null | grep -v -e rejects -e graded | head
    exit 1
fi
echo "base: $M"; echo "pairs: $V06 ($(wc -l < "$V06") rows)"
P30="-p boost_usr_prod --gres=gpu:1 -c 8 --mem=120G"
for v in "q30-a1:--lr 2e-4" "q30-a1-lr1:--lr 1e-4"; do
    n=${v%%:*}; lr=${v#*:}
    stale_round "$n"
    grep -q "merge + GGUF" "$G/$n/round.txt" 2>/dev/null && { echo "$n: packaged or queued already"; continue; }
    mkdir -p "$G/$n"
    if [ -e "$G/$n/adapter/adapter_config.json" ]; then
        j=""
    elif queued "eullm-s3-$n"; then
        j=$(squeue --me -h -n "eullm-s3-$n" -o %i | sort -n | tail -1)
    else
        j=$(S3_BASE=$M S3_PAIRS=$V06 S3_OUT=$G/$n S3_ARGS="--no-format-tokens --rank 16 $lr" \
            bash "$L/submit_chain.sh" "$L/sbatch_stage3.slurm" 8 -J "eullm-s3-$n" \
            --gres=gpu:3 --cpus-per-task=24 --mem=340G | awk '/submitted/{id=$3} END{print id}')
        [ -n "$j" ] || { echo "!! $n: the SFT chain was not submitted"; continue; }
    fi
    if [ -n "$j" ]; then
        NO_CDS=1 PKG_SBATCH=$P30 CB_SBATCH="--gres=gpu:2 --cpus-per-task=16 --mem=240G" \
            package "$n" "$M" "$j" | sed "s/^/$n: SFT last link $j, packaging /"
    else
        s=$(sbatch --parsable -p boost_usr_prod --gres=gpu:1 -c 8 --mem=120G -t 00:01:00 -J "eullm-ready-$n" --wrap true)
        NO_CDS=1 PKG_SBATCH=$P30 CB_SBATCH="--gres=gpu:2 --cpus-per-task=16 --mem=240G" \
            package "$n" "$M" "$s" | sed "s/^/$n: packaging /"
    fi
done
sleep 10; lanes_status | sed -n 4p
squeue --me -h -o "%j" | sed "s/-[0-9]*$//" | grep -E "q30" | sort | uniq -c
