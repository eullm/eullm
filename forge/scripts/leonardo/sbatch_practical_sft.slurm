#!/bin/bash
# Practical cases solved step by step (practical_sft.py): the teacher on the
# first GPU and the judge on the second (on three GPUs, given with
# --gres=gpu:3 --cpus-per-task=24 --mem=340G, the teacher takes two). Two
# GPUs since 2026-12-09, when 2-GPU jobs started and 3-GPU ones did not: half
# as many pairs an hour a chain, so a chain is given half the questions
# (--shard K/N with twice the N). Two-hour links of a chain; each resumes
# from the attempts logged by the one before.
#
#   PS_PROMPTS=$WORK/eullm_runs/grpo/prompts-practical.jsonl \
#   PS_OUT=$WORK/eullm_runs/reasoning/pratica-sft.jsonl \
#       bash forge/scripts/leonardo/submit_chain.sh \
#       forge/scripts/leonardo/sbatch_practical_sft.slurm 4 -J eullm-psft
#
# Settable:
#   PS_PROMPTS  GRPO rows of practical questions (required; several, space-separated)
#   PS_OUT      pairs JSONL (required)
#   PS_TEACHER  teacher GGUF (default Gemma 4 31B Q8_0, the corpus's teacher)
#   PS_JUDGE    judge GGUF (default the exams' and GRPO's, Qwen3-30B-A3B-Instruct-2507 Q8_0,
#               on the fast scratch, else on $WORK)
#   PS_ARGS     more practical_sft.py options (--n, --temperature, --limit)
#   PS_REPO     checkout to run (default: the one this file was submitted from)
#
#SBATCH --job-name=eullm-psft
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
if [ -n "${PS_REPO:-}" ]; then
    REPO="$PS_REPO"
elif [ -n "$SELF" ] && [ -f "$SELF" ]; then
    REPO="$(cd "$(dirname "$SELF")/../../.." && pwd)"
else
    REPO="${EULLM_REPO:-$WORK/eullm}"
fi
# shellcheck disable=SC1091
source "$REPO/forge/scripts/leonardo/env.sh"

F=/leonardo_scratch/fast/$(basename "$WORK")
TEACHER="${PS_TEACHER:-$F/models/gemma-4-31b-gguf/gemma-4-31B-it-Q8_0.gguf}"
# the judge lives on the fast scratch, as lanes.sh's $T (the first run of
# 2026-12-07 looked for it on $WORK and every link died at the check)
JQ=qwen3-30b-a3b-instruct-2507/qwen3-30b-a3b-instruct-2507-q8_0.gguf
JUDGE="${PS_JUDGE:-}"
if [ -z "$JUDGE" ]; then
    for d in "$F/gguf" "$WORK/gguf"; do [ -s "$d/$JQ" ] && { JUDGE="$d/$JQ"; break; }; done
fi
OUT="${PS_OUT:-}"
# shellcheck disable=SC2206
PROMPTS=(${PS_PROMPTS:-})
SERVER="${LCPP_SERVER:-$LCPP_DIR/build-cuda/bin/llama-server}"
fail=0
[ -n "$OUT" ] || { echo "[psft] PS_OUT is required" >&2; fail=1; }
[ "${#PROMPTS[@]}" -gt 0 ] || { echo "[psft] PS_PROMPTS is required" >&2; fail=1; }
for f in "${PROMPTS[@]}" "$TEACHER" "$JUDGE"; do [ -s "$f" ] || { echo "[psft] missing $f" >&2; fail=1; }; done
[ -x "$SERVER" ] || { echo "[psft] no llama-server at $SERVER" >&2; fail=1; }
[ "$fail" -eq 0 ] || exit 1
if [ -s "$(dirname "$SERVER")/../modules.txt" ] && command -v module >/dev/null 2>&1; then
    # shellcheck disable=SC2046
    module load $(cat "$(dirname "$SERVER")/../modules.txt") 2>/dev/null || true
fi
mkdir -p "$(dirname "$OUT")"
echo "[psft] repo $REPO ($(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo '?')), teacher $(basename "$TEACHER")"

# shellcheck disable=SC1091
source "$REPO/forge/scripts/leonardo/heartbeat.sh"
heartbeat_start

# shellcheck disable=SC2086
python "$REPO/forge/scripts/practical_sft.py" --prompts "${PROMPTS[@]}" --out "$OUT" \
    --serve "$TEACHER" --gpus 0,1 --judge-serve "$JUDGE" --judge-gpus 2 --llama-server "$SERVER" \
    --teacher "$(basename "$TEACHER" .gguf)" --stop-after 6300 ${PS_ARGS:-}
