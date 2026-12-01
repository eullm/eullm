#!/bin/bash
# Line B0 of the Fast Lane (docs/cineca/fastlane-plan.md): the all-reduce
# bandwidth between whole nodes, the first measure of Forge on more than one
# node. One job per node count, submitted in the evening (whole nodes asked
# for at 20:37 on 2026-11-04 started between 06:05 and 06:54):
#
#   for n in 1 2 4 8; do sbatch -N $n -J eullm-allreduce-$n \
#       forge/scripts/leonardo/sbatch_allreduce_bench.slurm; done
#
# One torchrun per node (srun), four processes each, rendezvous on the first
# node; NCCL picks the network itself, and its INIT/NET lines in the log say
# which (NET/IB is the InfiniBand, NET/Socket the service Ethernet: if it is
# the socket, the multi-node training of B1 would be as slow as the RPC of
# Mistral Large 4 was). Rows are appended to
# $WORK/eullm_runs/lineB/allreduce.jsonl. A few minutes of work; the 30
# minutes are a ceiling.
#
# Whole nodes by construction: listed in tests/test_leonardo_job_shape.py's
# WHOLE_NODE.
#
# Settable:
#   AB_SIZES  message sizes in MiB (default 1,16,64,256,1024)
#   AB_OUT    results (default $WORK/eullm_runs/lineB/allreduce.jsonl)
#   AB_REPO   checkout to run (default: the one this file was submitted from)
#
#SBATCH --job-name=eullm-allreduce
#SBATCH --partition=boost_usr_prod
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:4
#SBATCH --exclusive
#SBATCH --mem=480G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out

set -uo pipefail

SELF="$(scontrol show job "${SLURM_JOB_ID:-0}" 2>/dev/null |
        sed -n 's/.*Command=\([^ ]*\).*/\1/p' | head -1)"
if [ -n "${AB_REPO:-}" ]; then
    REPO="$AB_REPO"
elif [ -n "$SELF" ] && [ -f "$SELF" ]; then
    REPO="$(cd "$(dirname "$SELF")/../../.." && pwd)"
else
    REPO="${EULLM_REPO:-$WORK/eullm}"
fi
# shellcheck disable=SC1091
source "$REPO/forge/scripts/leonardo/env.sh"

OUT="${AB_OUT:-$WORK/eullm_runs/lineB/allreduce.jsonl}"
mkdir -p "$(dirname "$OUT")"
N="${SLURM_NNODES:-1}"
MASTER="$(scontrol show hostnames "${SLURM_JOB_NODELIST:-$(hostname)}" | head -1)"
PORT=$((29500 + ${SLURM_JOB_ID:-0} % 1000))
export NCCL_DEBUG="${NCCL_DEBUG:-INFO}" NCCL_DEBUG_SUBSYS="${NCCL_DEBUG_SUBSYS:-INIT,NET}"
echo "[allreduce] $N node(s), rendezvous $MASTER:$PORT, python $(command -v python)"

srun --nodes="$N" --ntasks="$N" --ntasks-per-node=1 --gres=gpu:4 --cpus-per-task=32 \
    python -m torch.distributed.run --nnodes="$N" --nproc-per-node=4 \
        --rdzv-backend=c10d --rdzv-endpoint="$MASTER:$PORT" --rdzv-id="${SLURM_JOB_ID:-0}" \
        "$REPO/forge/scripts/allreduce_bench.py" --sizes-mb "${AB_SIZES:-1,16,64,256,1024}" \
        --out "$OUT"
status=$?
echo "[allreduce] network NCCL used:"
grep -hoE "NET/(IB|Socket)[^ ]*( : [^ ]+)?" "logs/${SLURM_JOB_NAME:-eullm-allreduce}-${SLURM_JOB_ID:-0}.out" 2>/dev/null | sort | uniq -c | head -5
exit "$status"
