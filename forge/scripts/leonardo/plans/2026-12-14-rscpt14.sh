#!/bin/bash
# 14 December 2026: rs-cpt-m14 (the reasoning SFT on the CPT 14B) carries on
# from its last checkpoint with half the memory a step.
#
#   cd $WORK/eullm && git pull -q && bash forge/scripts/leonardo/plans/2026-12-14-rscpt14.sh
#
# Its chain of ten links (plans/2026-12-13-cpt14-resave.sh) ran five to step
# 1877 of 2912, at about 300 steps a link; the last four each resumed from
# checkpoint-1800, stopped at step 1809 asking device 1 for 3.31 GB with
# 3.07 GB free, and hung until the time limit. The packaging found no
# adapter and failed. The links carry on from checkpoint-1800 with one row
# a micro-batch and sixteen of them a step instead of two and eight: the
# same sixteen rows a step, in the same order (the Trainer skips step x
# accumulation micro-batches when it resumes, and its sampler's order does
# not depend on the batch size), so the run is the one it was, with half
# the activations and logits on the GPUs; and with the allocator's
# expandable segments (sbatch_stage3.slurm). Five links for the ~1,110
# steps left: one that finds the adapter written exits at once. Then the
# packaging, exams and closed book, as before.
# Idempotent: run again, it queues only what is missing.
cd "$WORK/eullm" || exit 1
grep -q "expandable_segments" forge/scripts/leonardo/sbatch_stage3.slurm ||
    { echo "!! git pull first: sbatch_stage3.slurm without expandable segments"; exit 1; }
source forge/scripts/leonardo/lanes.sh && type package >/dev/null && echo "lanes ok" || exit 1
sinfo -p lrd_all_serial -h -o %t 2>/dev/null | grep -qE "^(idle|mix|alloc)-?$" || export SERIAL_LIMIT=0
G1="--gres=gpu:1 --cpus-per-task=8 --mem=120G"
G2="--gres=gpu:2 --cpus-per-task=16 --mem=240G"

CM=$WORK/eullm_runs/cpt/m14-k10/merged
N=rs-cpt-m14
PC=$G/$N/pairs-combined.jsonl
SP=$WORK/eullm/forge/model_cards/legal-it-8b/system-prompt.txt
for f in "$CM/config.json" "$PC" "$SP"; do [ -s "$f" ] || { echo "!! missing: $f"; exit 1; }; done
if [ -e "$G/$N/adapter/adapter_config.json" ]; then
    echo "$N: trained already, its adapter is written"
else
    ck=$(ls -dv "$G/$N"/checkpoint-* 2>/dev/null | tail -1)
    [ -n "$ck" ] || { echo "!! $N: no checkpoint to carry on from"; exit 1; }
    echo "$N: carries on from $ck"
fi

live() { squeue --me -h -n "$1" -t PD,R,CF,S -o %i 2>/dev/null | grep -q .; }
stale_round "$N"
if grep -q "merge + GGUF" "$G/$N/round.txt" 2>/dev/null || live "eullm-s3-$N"; then
    echo "$N: queued already"
else
    # the pairs the first link fixed, as they are: the same rows a step
    # shellcheck disable=SC2086
    j=$(S3_BASE=$CM S3_PAIRS="$PC" S3_OUT=$G/$N \
        S3_ARGS="--no-format-tokens --max-length 4096 --batch-size 1 --grad-accum 16 --default-system-file $SP" \
        bash "$L/submit_chain.sh" "$L/sbatch_stage3.slurm" 5 -J "eullm-s3-$N" $G2 |
        awk '/submitted/{id=$3} END{print id}')
    [ -n "$j" ] || { echo "!! $N: the SFT chain was not submitted"; exit 1; }
    echo "$N: SFT last link $j, packaging $(PKG_SBATCH="-p boost_usr_prod $G1" CB_SBATCH="$G2" package "$N" "$CM" "$j")"
fi
sleep 5; squeue --me -h -o "%j" | sed "s/-[0-9]*$//" | grep -E -- "-$N$" | sort | uniq -c
