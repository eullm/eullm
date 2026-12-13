#!/bin/bash
# What the night of 12-13 December left undone (2026-12-13).
#
#   cd $WORK/eullm && git pull -q && bash forge/scripts/leonardo/plans/2026-12-13-fp8.sh
#
# 1  rs-m14 packaged again. Its packaging (66764032) stopped at llama.cpp's
#    "Can not map tensor 'lm_head.weight_scale_inv'", and its exams and
#    judges with it. Ministral-3-14B-Instruct-2512 ships in FP8 (280 scales);
#    transformers 5.22.1 dequantizes it to BF16 on an A100, then on save
#    writes every 2-D weight back in FP8 (lm_head and the embeddings too)
#    under a config without quantization_config, rounding the LoRA away.
#    load_text_model now keeps it in BF16 on save (identity.py,
#    keep_dequantized_on_save; tests/test_fp8_save.py), so the merge is run
#    again from the same FP8 start: the adapter itself was saved clean.
# 2  the practical exam of r2l-replay-g1-opd200s1 again: job 66896482 died
#    at load on "CUDA error: uncorrectable ECC error encountered", a fault
#    of its GPU, and the heartbeat cancelled its judge.
# 3  the 14B CPT (cpt-m14-k10) loads the same FP8 start and saves only at
#    its end: with this pull its last link saves in BF16. Printed: whether
#    it has ended already (then it saved in FP8, and is saved again from its
#    last checkpoint in a later step), and rs-cpt-m14 behind it.
#
# Idempotent: run again, it queues only what is missing.
cd "$WORK/eullm" || exit 1
grep -q "def keep_dequantized_on_save" forge/eullm_forge/identity.py ||
    { echo "!! git pull first: identity.py does not keep FP8 models in BF16 on save"; exit 1; }
source forge/scripts/leonardo/lanes.sh && type package >/dev/null && echo "lanes ok" || exit 1

# the serial partition nodes were down after the incident of 9 December:
# while none of them is up, every CPU step goes to one GPU
sinfo -p lrd_all_serial -h -o %t 2>/dev/null | grep -qE "^(idle|mix|alloc)-?$" || export SERIAL_LIMIT=0

M14=$WORK/models/Ministral-3-14B-Instruct-2512
G1="--gres=gpu:1 --cpus-per-task=8 --mem=120G"
G2="--gres=gpu:2 --cpus-per-task=16 --mem=240G"

# 1. rs-m14: stale_round sets the failed round aside, package queues the
#    merge, the GGUF, the exams (two hours each: a 14B) and the closed book
n=rs-m14
stale_round "$n"
if grep -q "merge + GGUF" "$G/$n/round.txt" 2>/dev/null; then
    echo "$n: packaged or queued already"
elif [ ! -e "$G/$n/adapter/adapter_config.json" ] || [ ! -f "$M14/config.json" ]; then
    echo "!! $n: no adapter at $G/$n/adapter or no start at $M14"
else
    r=$(sbatch --parsable -p boost_usr_prod $G1 -t 00:01:00 -J "eullm-ready-$n" --wrap true)
    p=$(EXAM_TIME=02:00:00 PKG_SBATCH="-p boost_usr_prod $G1" CB_SBATCH="$G2" package "$n" "$M14" "$r")
    echo "$n: packaging ${p:-not submitted}"
fi

# 2. the practical exam of r2l-replay-g1-opd200s1 and its judge
n=r2l-replay-g1-opd200s1
a=$E/practical-answers/answers-$n-q4-hyb.jsonl
if [ -s "$a" ] || queued "eullm-exam-$n"; then
    echo "$n: practical answered or queued already"
elif [ ! -s "$G/$n/gguf/$n-q4_k_m.gguf" ]; then
    echo "!! $n: no GGUF at $G/$n/gguf"
else
    # shellcheck disable=SC2086
    x=$(EXAM_MODELS="$n-q4=$G/$n/merged" EXAM_GGUF="$n-q4=$G/$n/gguf/$n-q4_k_m.gguf" \
        EXAM_ITEMS="$E/practical-dev.jsonl" EXAM_OUT="$E/practical-answers" \
        EXAM_NORMS="$WORK/norms/legislazione_*.chunks.jsonl" EXAM_OPEN_ONLY=1 EXAM_OPEN_TAG=hyb \
        EXAM_OPEN_ARGS="" EXAM_EMBEDDER=Qwen/Qwen3-Embedding-0.6B EXAM_RERANKER=Qwen/Qwen3-Reranker-0.6B \
        sbatch --parsable -J "eullm-exam-$n" -t 01:00:00 "$L/sbatch_norm_exam.slurm")
    j=$(sbatch --parsable -t 00:40:00 -d "afterany:$x" \
        --export="ALL,JUDGE_DIR=$E/practical-answers,JUDGE_QUIET=1,JUDGE_GLOB=answers-$n-q4-hyb.jsonl,JUDGE_ARGS=--rubric v3 --graded-dir $E/practical-answers" \
        "$L/sbatch_judge.slurm")
    echo "$n: practical exam $x, judge $j"
fi

# 3. the 14B CPT
c=$WORK/eullm_runs/cpt/m14-k10
if [ -e "$c/DONE" ]; then
    python3 -c "import sys; sys.path.insert(0, 'forge'); from eullm_forge.identity import refuse_unmarked_fp8 as r; r(sys.argv[1])" "$c/merged" 2>/dev/null &&
        echo "cpt-m14-k10: ended, saved in BF16" ||
        echo "!! cpt-m14-k10: ended before this fix and saved in FP8: to be saved again from its last checkpoint"
else
    echo "cpt-m14-k10: $(squeue --me -h -n eullm-cpt-m14-k10 -o %i | wc -l) links queued, its last saves in BF16"
fi
echo "rs-cpt-m14: $(squeue --me -h -n eullm-s3-rs-cpt-m14 -o %i | wc -l) SFT links queued behind it"
