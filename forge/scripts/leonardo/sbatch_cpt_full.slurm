#!/bin/bash
# Continued pretraining of every weight (cpt_full.py): one torchrun per node,
# a rank per GPU, rendezvous on the first node, FSDP over all of them. NCCL
# takes the InfiniBand with GPUDirect (B0, 2026-12-04).
#
#   CPT_MODEL=$WORK/models/Ministral-3-14B-Instruct-2512 CPT_OUT=$WORK/eullm_runs/cpt/m14-k10 \
#   CPT_DATA="<corpus files>" CPT_REPLAY=<rendered open-book pairs> \
#       bash forge/scripts/leonardo/submit_chain.sh \
#       forge/scripts/leonardo/sbatch_cpt_full.slurm 16 \
#       -N 2 --gres=gpu:4 -c 32 --mem=480G --exclusive -J eullm-cpt-m14
#
# Three GPUs of a node by default, the shape that starts: an 8B with AdamW
# is about 42 GiB a GPU over three (the smoke test of 2026-12-07 measured
# 32 GiB over four), and the 8B's whole-node chain had no planned start
# after 14 hours. A 14B (about 224 GB of state) takes three GPUs on each of
# two nodes (-N 2, about 41 GiB a GPU), or whole nodes asked on the command
# line as above. The ranks a node follow the GPUs Slurm gives.
# Each two-hour link resumes from the last checkpoint and stops cleanly
# before its time; a link that finds the run done (CPT_OUT/DONE) exits at once.
#
# Settable:
#   CPT_MODEL   starting model, HF directory (required)
#   CPT_OUT     run directory (required)
#   CPT_DATA    corpus files, space-separated (required)
#   CPT_REPLAY  open-book pairs rendered as text, space-separated (optional)
#   CPT_ARGS    more cpt_full.py options (--epochs, --lr, --max-steps, --replay-share)
#   CPT_REPO    checkout to run (default: the one this file was submitted from)
#
#SBATCH --job-name=eullm-cpt
#SBATCH --partition=boost_usr_prod
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=24
#SBATCH --gres=gpu:3
#SBATCH --mem=340G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out

set -uo pipefail
SELF="$(scontrol show job "${SLURM_JOB_ID:-0}" 2>/dev/null |
        sed -n 's/.*Command=\([^ ]*\).*/\1/p' | head -1)"
if [ -n "${CPT_REPO:-}" ]; then
    REPO="$CPT_REPO"
elif [ -n "$SELF" ] && [ -f "$SELF" ]; then
    REPO="$(cd "$(dirname "$SELF")/../../.." && pwd)"
else
    REPO="${EULLM_REPO:-$WORK/eullm}"
fi
# shellcheck disable=SC1091
source "$REPO/forge/scripts/leonardo/env.sh"

OUT="${CPT_OUT:-}"
fail=0
[ -f "${CPT_MODEL:-}/config.json" ] || { echo "[cpt] no model at '${CPT_MODEL:-}'" >&2; fail=1; }
[ -n "$OUT" ] || { echo "[cpt] CPT_OUT is required" >&2; fail=1; }
# shellcheck disable=SC2206
DATA=(${CPT_DATA:-})
# shellcheck disable=SC2206
REPLAY=(${CPT_REPLAY:-})
[ "${#DATA[@]}" -gt 0 ] || { echo "[cpt] CPT_DATA is required" >&2; fail=1; }
for f in "${DATA[@]}" "${REPLAY[@]}"; do [ -s "$f" ] || { echo "[cpt] missing $f" >&2; fail=1; }; done
[ "$fail" -eq 0 ] || exit 1
if [ -e "$OUT/DONE" ]; then echo "[cpt] $OUT is done"; exit 0; fi

# fewer fragments between the gathered layers (PyTorch's own advice in the
# out-of-memory error of the smoke test, 2026-12-07)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
N="${SLURM_NNODES:-1}"
# the GPUs and cores of each node, as asked (the header's three, or a whole node)
GPN="${SLURM_GPUS_ON_NODE:-$(echo "${CUDA_VISIBLE_DEVICES:-0,1,2}" | tr , "\n" | grep -c .)}"
CPN="${SLURM_CPUS_PER_TASK:-24}"
MASTER="$(scontrol show hostnames "${SLURM_JOB_NODELIST:-$(hostname)}" | head -1)"
PORT=$((29500 + ${SLURM_JOB_ID:-0} % 1000))
echo "[cpt] repo $REPO ($(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo '?')), $N node(s) of $GPN GPUs, model $CPT_MODEL"

# shellcheck disable=SC1091
source "$REPO/forge/scripts/leonardo/heartbeat.sh"
heartbeat_start

# shellcheck disable=SC2086
srun --nodes="$N" --ntasks="$N" --ntasks-per-node=1 --gres=gpu:"$GPN" --cpus-per-task="$CPN" \
    python -m torch.distributed.run --nnodes="$N" --nproc-per-node="$GPN" \
        --rdzv-backend=c10d --rdzv-endpoint="$MASTER:$PORT" --rdzv-id="${SLURM_JOB_ID:-0}" \
        "$REPO/forge/scripts/cpt_full.py" --model "$CPT_MODEL" --out "$OUT" \
        --data "${DATA[@]}" ${REPLAY[*]:+--replay ${REPLAY[*]}} --stop-after 6300 ${CPT_ARGS:-}
