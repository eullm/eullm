#!/bin/bash
# GRPO prompts of practical questions (make_practical_prompts.py, roadmap
# 1.2): the retrieval models on the first GPU, one teacher llama-server on
# each of the others. Two GPUs, a chain of two-hour links:
#
#   PP_TEACHER=$WORK/gguf/qwen3.6-27b/qwen3.6-27b-q8_0.gguf \
#       bash forge/scripts/leonardo/submit_chain.sh \
#       forge/scripts/leonardo/sbatch_practical_prompts.slurm 2 -J eullm-pp
#
# Each answered group goes to PP_OUT.progress as it comes; a link stops asking
# after PP_STOP seconds and the next one asks only the groups left. The link
# that answers the last group writes PP_OUT, mixed with PP_MIX; a link that
# finds it exits at once. Seeds 3 and 4 took 54 minutes on three GPUs (two
# teachers, 2026-12-08); on two (one teacher) a seed is about 110 minutes,
# so two links, of which the second mostly exits at once. Until 2026-12-09
# this was one 3-GPU job that wrote only at the end: on two GPUs it could
# have lost the whole run at the wall time, and 3-GPU jobs did not start.
# No article of an exam in $WORK/eval (the practical exam's groups included)
# is in a prompt. Retrieval is the released models' hybrid one, as the exams
# ask. Counts only.
#
# Settable:
#   PP_TEACHER   teacher GGUF (default Qwen3.6-27B Q8_0: not the judge's model)
#   PP_OUT       prompts file (default $WORK/eullm_runs/grpo/prompts-practical.jsonl)
#   PP_MIX       prompts files whose rows come first (default prompts-judge.jsonl)
#   PP_NORMS     legislation files (default $WORK/norms/legislazione_*.chunks.jsonl)
#   PP_ARGS      more make_practical_prompts.py options, e.g. "--per-code 200"
#   PP_STOP      seconds of asking a link (default 6300: 105 minutes, for the
#                start-up, the retrieval index and the last answers in flight)
#   PP_REPO      checkout to run (default: the one this file was submitted from)
#
#SBATCH --job-name=eullm-practical-prompts
#SBATCH --partition=boost_usr_prod
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:2
#SBATCH --mem=240G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out

set -uo pipefail

SELF="$(scontrol show job "${SLURM_JOB_ID:-0}" 2>/dev/null |
        sed -n 's/.*Command=\([^ ]*\).*/\1/p' | head -1)"
if [ -n "${PP_REPO:-}" ]; then
    REPO="$PP_REPO"
elif [ -n "$SELF" ] && [ -f "$SELF" ]; then
    REPO="$(cd "$(dirname "$SELF")/../../.." && pwd)"
else
    REPO="${EULLM_REPO:-$WORK/eullm}"
fi
# shellcheck disable=SC1091
source "$REPO/forge/scripts/leonardo/env.sh"

TEACHER="${PP_TEACHER:-$WORK/gguf/qwen3.6-27b/qwen3.6-27b-q8_0.gguf}"
OUT="${PP_OUT:-$WORK/eullm_runs/grpo/prompts-practical.jsonl}"
# shellcheck disable=SC2206
MIX=(${PP_MIX:-$WORK/eullm_runs/grpo/prompts-judge.jsonl})
# shellcheck disable=SC2206
NORMS=(${PP_NORMS:-$WORK/norms/legislazione_*.chunks.jsonl})
EXAMS=()
for f in "$WORK"/eval/practical-dev.jsonl "$WORK"/eval/practical-heldout.jsonl \
         "$WORK"/eval/norm-exam*.jsonl; do
    [ -s "$f" ] && EXAMS+=("$f")
done
SERVER="${LCPP_SERVER:-$LCPP_DIR/build-cuda/bin/llama-server}"
GPUS="$(nvidia-smi -L 2>/dev/null | wc -l)"

if [ -s "$OUT" ]; then
    echo "[pp] $OUT is written: nothing left to do"
    exit 0
fi
fail=0
[ -s "$TEACHER" ] || { echo "[pp] no teacher GGUF at $TEACHER" >&2; fail=1; }
[ -x "$SERVER" ] || { echo "[pp] no llama-server at $SERVER" >&2; fail=1; }
for f in "${NORMS[@]}" "${MIX[@]}"; do [ -s "$f" ] || { echo "[pp] missing $f" >&2; fail=1; }; done
[ -s "$WORK/eval/practical-dev.jsonl" ] ||
    { echo "[pp] no practical exam yet: its articles must be left out first" >&2; fail=1; }
[ "$GPUS" -ge 2 ] || { echo "[pp] $GPUS GPU(s) visible: retrieval and a teacher need two" >&2; fail=1; }
[ "$fail" -eq 0 ] || exit 1
echo "[pp] ${#EXAMS[@]} exam file(s) whose articles are left out"

if [ -s "$(dirname "$SERVER")/../modules.txt" ] && command -v module >/dev/null 2>&1; then
    # shellcheck disable=SC2046
    module load $(cat "$(dirname "$SERVER")/../modules.txt") 2>/dev/null || true
fi
DEVS="${CUDA_VISIBLE_DEVICES:-$(seq -s, 0 $((GPUS - 1)))}"
echo "[pp] repo $REPO ($(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo '?')), GPUs $DEVS"

# shellcheck disable=SC1091
source "$REPO/forge/scripts/leonardo/heartbeat.sh"
heartbeat_start

# shellcheck disable=SC2086
python "$REPO/forge/scripts/make_practical_prompts.py" --norms "${NORMS[@]}" \
    --exclude-exam "${EXAMS[@]}" --mix "${MIX[@]}" \
    --embedder Qwen/Qwen3-Embedding-0.6B --reranker Qwen/Qwen3-Reranker-0.6B \
    --retrieval-cache "$WORK/eval/retrieval-cache" \
    --serve "$TEACHER" --gpus "$DEVS" --llama-server "$SERVER" --out "$OUT" \
    --stop-after "${PP_STOP:-6300}" ${PP_ARGS:-}
