#!/bin/bash
# OPD prompts about articles that do not exist (make_nonexistent_prompts.py),
# after the rows of an OPD prompts file, written to the prompts.jsonl of one
# or more OPD lanes. Building the statute index takes more than a login
# node's ten minutes of CPU time, hence a job: CPU work, on one GPU of
# boost_usr_prod while the serial partition is down (forge/CLAUDE.md, rule 4).
#
#   NX_MIX=$G/r2l-k50-g1-opd/prompts.jsonl NX_OUT="$G/a/prompts.jsonl $G/b/prompts.jsonl" \
#       sbatch forge/scripts/leonardo/sbatch_nx_prompts.slurm
#
# Settable:
#   NX_MIX       the OPD prompts file whose rows come first, unchanged (required)
#   NX_OUT       the files to write, space-separated (required); each is
#                replaced whole, never left half-written
#   NX_EXCLUDE   exam files whose articles are never drawn (default: the
#                statute exams, the traps, the closed book and the practical exam)
#   NX_PER_CODE  absent articles a code (default 60)
#   NX_REPO      checkout to run (default: the one this file was submitted from)
#
#SBATCH --job-name=eullm-nx-prompts
#SBATCH --partition=boost_usr_prod
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=120G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out

set -uo pipefail

SELF="$(scontrol show job "${SLURM_JOB_ID:-0}" 2>/dev/null |
        sed -n 's/.*Command=\([^ ]*\).*/\1/p' | head -1)"
if [ -n "${NX_REPO:-}" ]; then
    REPO="$NX_REPO"
elif [ -n "$SELF" ] && [ -f "$SELF" ]; then
    REPO="$(cd "$(dirname "$SELF")/../../.." && pwd)"
else
    REPO="${EULLM_REPO:-$WORK/eullm}"
fi
# shellcheck disable=SC1091
source "$REPO/forge/scripts/leonardo/env.sh"

E="$WORK/eval"
MIX="${NX_MIX:-}"
OUTS="${NX_OUT:-}"
[ -s "$MIX" ] || { echo "[nx] NX_MIX is required and must be a non-empty file: '$MIX'" >&2; exit 1; }
[ -n "$OUTS" ] || { echo "[nx] NX_OUT is empty: nothing to write" >&2; exit 1; }
# shellcheck disable=SC2086
EXCL="${NX_EXCLUDE:-$(ls $E/norm-exam*.jsonl $E/lexia/lexia-trappole.jsonl \
    $E/closed-book.jsonl $E/practical-dev.jsonl 2>/dev/null | tr '\n' ' ')}"
first="${OUTS%% *}"
TMP="$(dirname "$first")/.nx-${SLURM_JOB_ID:-$$}.jsonl"
trap 'rm -f "$TMP"' EXIT
echo "[nx] repo    $REPO ($(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo '?'))"
echo "[nx] mix     $MIX"
echo "[nx] exclude $EXCL"

# shellcheck disable=SC2086
python "$REPO/forge/scripts/make_nonexistent_prompts.py" \
    --norms $WORK/norms/legislazione_*.chunks.jsonl --exclude $EXCL \
    --per-code "${NX_PER_CODE:-60}" --mix-with "$MIX" --out "$TMP" || exit 1
n_mix=$(wc -l < "$MIX"); n=$(wc -l < "$TMP")
[ "$n" -gt "$n_mix" ] || { echo "[nx] no absent-article row was added" >&2; exit 1; }
echo "[nx] $n_mix rows of the mix, $((n - n_mix)) about absent articles"
for o in $OUTS; do
    cp "$TMP" "$o.tmp" && mv "$o.tmp" "$o" && echo "[nx] wrote $o" || exit 1
done
