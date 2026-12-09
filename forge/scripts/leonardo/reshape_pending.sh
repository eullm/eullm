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
# new questions: a waiting 3-GPU questions job is one job that was meant to
# finish in one link; since the same day the questions resume and are a
# 2-GPU chain (plans/2026-12-09-two-gpu.sh sends them again in that shape).
#
#   bash forge/scripts/leonardo/reshape_pending.sh           # what it would move
#   bash forge/scripts/leonardo/reshape_pending.sh --apply   # move, then read back
#
# scontrol update (rule 3 of forge/CLAUDE.md): Gres replaces the list, so the
# job's other entries (tmpfs) are kept; memory in MiB; every job is read back
# with scontrol show job and reported moved, or not moved with what it shows.
# MinCPUsNode does not follow CPUsPerTask: on 2026-12-09 the first run left
# all 60 jobs with two GPUs, 240 GB, CPUs/Task=16 and MinCPUsNode=24, which
# a node with two free GPUs and 16 free cores cannot take. It is set too,
# in an update of its own, and a job moved half way is finished on a rerun.
# RESHAPE_NAMES: another regular expression of job names.
set -uo pipefail
APPLY=0
[ "${1:-}" = "--apply" ] && APPLY=1
RE="${RESHAPE_NAMES:-^eullm-(judge|psft-.+)$}"
CPUS=16
MEM_MB=245760          # 240G
moved=0; kept=0; seen=0
shape() {  # id: its GPUs, CPUs and memory as scontrol shows them
    scontrol show job "$1" 2>/dev/null |
        grep -oE "TresPerNode=[^ ]+|MinCPUsNode=[0-9]+|MinMemoryNode=[^ ]+" | tr "\n" " "
}
done_shape() { echo "$1" | grep -q "gpu:2" && echo "$1" | grep -q "MinCPUsNode=$CPUS " &&
               echo "$1" | grep -q "MinMemoryNode=240G"; }
while read -r id name tres; do
    [[ "$name" =~ $RE ]] || continue
    case "$tres" in *gpu:3*|*gpu:2*) ;; *) continue ;; esac
    now=$(shape "$id")
    done_shape "$now" && continue          # moved already
    case "$tres" in *gpu:2*) echo "$now" | grep -q "MinCPUsNode=24 " || continue ;; esac
    seen=$((seen + 1))
    # gres/gpu:3,gres/tmpfs:10g -> gpu:2,tmpfs:10g
    gres=$(echo "$tres" | sed -e "s#gres/##g" -e "s#gpu:3#gpu:2#")
    if [ "$APPLY" = 0 ]; then
        echo "would move $id $name: $now-> Gres=$gres CPUsPerTask=$CPUS MinCPUsNode=$CPUS MinMemoryNode=$MEM_MB"
        continue
    fi
    scontrol update JobId="$id" Gres="$gres" CPUsPerTask="$CPUS" MinMemoryNode="$MEM_MB" 2>&1 |
        sed "s/^/  $id: /"
    scontrol update JobId="$id" NumCPUs="$CPUS" MinCPUsNode="$CPUS" 2>&1 | sed "s/^/  $id: /"
    now=$(shape "$id")
    if done_shape "$now"; then
        moved=$((moved + 1)); echo "moved     $id $name: $now"
    else
        kept=$((kept + 1)); echo "NOT moved $id $name: $now"
    fi
done < <(squeue --me -h -t PD -o "%i %j %b")
if [ "$APPLY" = 0 ]; then
    echo "$seen waiting job(s) would be moved; run again with --apply"
else
    echo "$moved moved, $kept not moved (of $seen)"
    [ "$kept" -eq 0 ] || echo "!! a job not moved keeps its old shape and still runs as it was: send this output"
fi
