#!/bin/bash
# Grade legal-eval answers with Qwen3-30B-A3B-Instruct-2507 (judge_answers.py).
#
#   sbatch --export=ALL,JUDGE_DIR=$WORK/eullm_runs/stage3/eval \
#       forge/scripts/leonardo/sbatch_judge.slurm
#
# Grades every answers-*.jsonl in JUDGE_DIR and appends one row per model to
# JUDGE_DIR/graded.csv. Two GPUs, 16 cores, 240 GB, two hours: the 61 GB
# bf16 model spread over two A100s of 64 GB (about 31 GB each, the batch's
# cache a few more). It had three, the pair generation's shape, until
# 2026-12-09: that day Leonardo was full (9,108 jobs waiting, 36 nodes idle),
# one- and two-GPU jobs started within minutes and every three-GPU one
# waited with no planned start, the judges of every exam among them. The
# grades do not change with the GPUs: the same weights in bf16, greedy, the
# layers placed over two devices instead of three. Ten items for five models
# is a few minutes of generation; most of the job is loading the weights.
#
# JUDGE_ARGS passes options through, e.g. to grade answers already given under
# the version-2 rubrics into a directory of their own, leaving these grades:
#   JUDGE_ARGS="--rubric v2 --graded-dir $WORK/eval/devbig-graded-v2"
#
# Settable: JUDGE_DIR (required), JUDGE_GLOB (default answers-*.jsonl), JUDGE_QUIET, JUDGE_ARGS,
# JUDGE_REPO (default: the checkout this file was submitted from).
#
#SBATCH --job-name=eullm-judge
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
if [ -n "${JUDGE_REPO:-}" ]; then
    REPO="$JUDGE_REPO"
elif [ -n "$SELF" ] && [ -f "$SELF" ]; then
    REPO="$(cd "$(dirname "$SELF")/../../.." && pwd)"
else
    REPO="${EULLM_REPO:-$WORK/eullm}"
fi
# shellcheck disable=SC1091
source "$REPO/forge/scripts/leonardo/env.sh"

DIR="${JUDGE_DIR:-}"
GLOB="${JUDGE_GLOB:-answers-*.jsonl}"
echo "[judge] repo   $REPO"
echo "[judge] commit $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo '?')"
echo "[judge] dir    $DIR"

[ -n "$DIR" ] && [ -d "$DIR" ] || { echo "[judge] JUDGE_DIR is required and must exist" >&2; exit 1; }
# The graded files this job writes match the same glob; never grade those.
FILES=()
for f in "$DIR"/$GLOB; do
    case "$f" in *.graded.jsonl) ;; *) [ -f "$f" ] && FILES+=("$f") ;; esac
done
[ "${#FILES[@]}" -gt 0 ] || { echo "[judge] no $GLOB in $DIR" >&2; exit 1; }
echo "[judge] files  ${FILES[*]}"

# shellcheck disable=SC1091
source "$REPO/forge/scripts/leonardo/heartbeat.sh"
heartbeat_start

# JUDGE_QUIET=1 for the held-out exam: its item ids name the articles asked.
# shellcheck disable=SC2086
python "$REPO/forge/scripts/judge_answers.py" "${FILES[@]}" --csv "$DIR/graded.csv" \
    ${JUDGE_QUIET:+--quiet} ${JUDGE_ARGS:-}
