#!/bin/bash
# Move our WAITING three-GPU jobs to two GPUs in place, on a day when Leonardo
# starts two-GPU jobs and not three-GPU ones.
#
# 2026-12-09: 9,108 jobs waiting in boost_usr_prod, 36 nodes idle; our 1- and
# 2-GPU jobs started within minutes, every 3-GPU one waited on "Priority"
# with no planned start. A partly used node keeps one or two GPUs free, not
# three. Only the jobs that do the same work on two GPUs are moved:
#   eullm-judge     the 61 GB judge in bf16, spread by device_map over the
#                   GPUs it has: two of 64 GB hold it (sbatch_judge.slurm asks
#                   for two since this day); the same grades
#   eullm-psft-*    practical_sft.py fits one teacher and the judge on two
#                   GPUs (fit_gpus): the same pairs, half as many an hour
# Not moved: the CPT (it needs three GPUs' memory), the 30B's chains, and the
# new questions (make_practical_prompts.py writes its file only at the end of
# one two-hour job, with retrieval on a GPU of its own: on two GPUs it may
# not finish in time).
#
#   bash forge/scripts/leonardo/reshape_pending.sh           # what it would move
#   bash forge/scripts/leonardo/reshape_pending.sh --apply   # move, then read back
#
# scontrol update (rule 3 of forge/CLAUDE.md): Gres replaces the list, so the
# job's other entries (tmpfs) are kept; memory in MiB; every job is read back
# with scontrol show job and reported moved, or not moved with what it shows.
# RESHAPE_NAMES: another regular expression of job names.
set -uo pipefail
APPLY=0
[ "${1:-}" = "--apply" ] && APPLY=1
RE="${RESHAPE_NAMES:-^eullm-(judge|psft-.+)$}"
CPUS=16
MEM_MB=245760          # 240G
moved=0; kept=0; seen=0
while read -r id name tres; do
    [[ "$name" =~ $RE ]] || continue
    case "$tres" in *gpu:3*) ;; *) continue ;; esac
    seen=$((seen + 1))
    # gres/gpu:3,gres/tmpfs:10g -> gpu:2,tmpfs:10g
    gres=$(echo "$tres" | sed -e "s#gres/##g" -e "s#gpu:3#gpu:2#")
    if [ "$APPLY" = 0 ]; then
        echo "would move $id $name: $tres -> Gres=$gres CPUsPerTask=$CPUS MinMemoryNode=$MEM_MB"
        continue
    fi
    scontrol update JobId="$id" Gres="$gres" CPUsPerTask="$CPUS" MinMemoryNode="$MEM_MB" 2>&1 |
        sed "s/^/  $id: /"
    show=$(scontrol show job "$id" 2>/dev/null)
    g=$(echo "$show" | grep -o "TresPerNode=[^ ]*" | head -1)
    c=$(echo "$show" | grep -o "MinCPUsNode=[0-9]*" | head -1)
    m=$(echo "$show" | grep -o "MinMemoryNode=[^ ]*" | head -1)
    if echo "$g" | grep -q "gpu:2" && [ "$c" = "MinCPUsNode=$CPUS" ] && [ "$m" = "MinMemoryNode=240G" ]; then
        moved=$((moved + 1)); echo "moved     $id $name: $g $c $m"
    else
        kept=$((kept + 1)); echo "NOT moved $id $name: $g $c $m"
    fi
done < <(squeue --me -h -t PD -o "%i %j %b")
if [ "$APPLY" = 0 ]; then
    echo "$seen waiting job(s) would be moved; run again with --apply"
else
    echo "$moved moved, $kept not moved (of $seen)"
    [ "$kept" -eq 0 ] || echo "!! a job not moved keeps its old shape and still runs as it was: send this output"
fi
