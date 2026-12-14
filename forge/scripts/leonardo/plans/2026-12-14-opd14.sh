#!/bin/bash
# 14 December 2026: the OPD toward r2l on the CPT 14B, as on the CPT 8B.
#
#   cd $WORK/eullm && git pull -q && bash forge/scripts/leonardo/plans/2026-12-14-opd14.sh
#
# 200 OPD steps toward r2l took the CPT 8B (cpt-r2l-k10) from 132 of 472 on
# devbig to 441, from 56 to 80 on the practical exam, and kept its knowledge
# probe at 74 (experiments log, section 41). The CPT 14B (cpt-m14-k10) knows
# 70% of the probe (the untrained 14B 36) with devbig 425 and practical 69:
# the same 200 steps from it, seeds 0 and 1 (the 8B's two seeds were 11
# apart on the practical). The teacher is r2l, an 8B of the same vocabulary:
# smaller than the student, but with the source in front and the format to
# teach. No 400 steps: the replay model's second 200 took devbig from 444 to
# 365.
#
# The 14B student fits one GPU (28 GB in bf16, a LoRA, gradient
# checkpointing), the teacher the other: the lane's two GPUs. Three links of
# two hours: an 8B did 200 steps in one, a 14B is slower, and a link that
# finds the run done exits at once. Packaging on one GPU and the closed book
# on two, as for the other 14Bs; then the knowledge probe on both seeds.
# Idempotent: run again, it queues only what is missing.
cd "$WORK/eullm" || exit 1
source forge/scripts/leonardo/lanes.sh && type opd probe >/dev/null && echo "lanes ok" || exit 1
sinfo -p lrd_all_serial -h -o %t 2>/dev/null | grep -qE "^(idle|mix|alloc)-?$" || export SERIAL_LIMIT=0
G1="--gres=gpu:1 --cpus-per-task=8 --mem=120G"
G2="--gres=gpu:2 --cpus-per-task=16 --mem=240G"

CS=$WORK/eullm_runs/cpt/m14-k10/merged
[ -e "$CS/config.json" ] || { echo "!! no CPT 14B at $CS"; exit 1; }
# saved before the fix of section 40, its weights were FP8 read as BF16
if grep -q "_scale_inv" "$CS"/*.index.json 2>/dev/null; then
    echo "!! $CS has FP8 scales: plans/2026-12-13-cpt14-resave.sh first"; exit 1
fi
[ -e "$R/config.json" ] || { echo "!! no teacher at $R"; exit 1; }

for n in "cpt-m14-k10-opd200|--steps 200" "cpt-m14-k10-opd200s1|--steps 200 --seed 1"; do
    IFS="|" read -r m args <<< "$n"
    echo "$m: packaging $(OPD_LINKS=3 PKG_SBATCH="-p boost_usr_prod $G1" CB_SBATCH="$G2" \
        opd "$m" "$CS" "$R" "$args" "")"
done
probe eullm-knowledge-probe-opd14 cpt14-opd200s1 \
    cpt14-opd200=cpt-m14-k10-opd200 cpt14-opd200s1=cpt-m14-k10-opd200s1

sleep 5; squeue --me -h -o "%j" | sed "s/-[0-9]*$//" | grep -E "m14-k10-opd|probe-opd14" | sort | uniq -c
