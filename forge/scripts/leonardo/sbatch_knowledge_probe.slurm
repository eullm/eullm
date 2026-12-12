#!/bin/bash
# The knowledge probe (knowledge_probe.py): what each model knows of the
# statutes, read off the log-probabilities it gives the closed book's facts,
# with no answer to score. One GPU, the models one at a time in bf16 (an 8B
# or a 14B fits an A100 64GB), a few minutes each: ten models, the 14B
# among them, took 23 minutes (2026-12-12), so an hour holds about 25.
#
#   KP_MODELS="r2l=$WORK/models-keep/r2l-steps-8b-quote cand=<dir>" \
#       sbatch forge/scripts/leonardo/sbatch_knowledge_probe.slurm
#
# Settable:
#   KP_MODELS  label=dir pairs, space-separated (required); a dir without
#              config.json is skipped with a line, the others are probed
#   KP_ITEMS   the closed-book suite (default $WORK/eval/closed-book.jsonl)
#   KP_OUT     the csv the rows are appended to (default $WORK/eval/knowledge-probe.csv)
#   KP_REPO    checkout to run (default: the one this file was submitted from)
#
#SBATCH --job-name=eullm-knowledge-probe
#SBATCH --partition=boost_usr_prod
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=120G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out

set -uo pipefail

SELF="$(scontrol show job "${SLURM_JOB_ID:-0}" 2>/dev/null |
        sed -n 's/.*Command=\([^ ]*\).*/\1/p' | head -1)"
if [ -n "${KP_REPO:-}" ]; then
    REPO="$KP_REPO"
elif [ -n "$SELF" ] && [ -f "$SELF" ]; then
    REPO="$(cd "$(dirname "$SELF")/../../.." && pwd)"
else
    REPO="${EULLM_REPO:-$WORK/eullm}"
fi
# shellcheck disable=SC1091
source "$REPO/forge/scripts/leonardo/env.sh"

ITEMS="${KP_ITEMS:-$WORK/eval/closed-book.jsonl}"
OUT="${KP_OUT:-$WORK/eval/knowledge-probe.csv}"
[ -n "${KP_MODELS:-}" ] || { echo "[kp] KP_MODELS is empty: nothing to probe" >&2; exit 1; }
[ -s "$ITEMS" ] || { echo "[kp] no closed-book suite at $ITEMS" >&2; exit 1; }
echo "[kp] repo  $REPO ($(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo '?'))"
echo "[kp] out   $OUT"

# shellcheck disable=SC2086
python "$REPO/forge/scripts/knowledge_probe.py" --items "$ITEMS" --models $KP_MODELS --out "$OUT"
