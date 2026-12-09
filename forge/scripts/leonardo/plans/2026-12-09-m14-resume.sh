#!/bin/bash
# The 14B's CPT (cpt-m14-k10) back in the queue after the link that died on
# a checkpoint cut off while saving (2026-12-09).
#
#   cd $WORK/eullm && git pull -q && bash forge/scripts/leonardo/plans/2026-12-09-m14-resume.sh
#
# Link 66723864 reached its wall time while saving checkpoint-1690 (TIMEOUT
# after 2:03); link 66723865 resumed from it and died in 4 minutes on its
# missing trainer_state.json, and the heartbeat cancelled everything behind
# it: the rest of the chain, its packaging and exams, and rs-cpt-m14 with
# its own. cpt_full.py now resumes from the newest COMPLETE checkpoint (the
# Trainer removes the older one only after the new one is whole, so it is
# there), sets the cut-off one aside, and prints how long each save takes;
# the 14B's links stop at 90 minutes instead of 105, for its save.
#
# This checks that a complete checkpoint exists, then runs again, each
# idempotent: the CPT plan (it queues the 14B's chain and its baseline; the
# 8B's chain is queued and left as it is), the rsft plan (it queues
# rs-cpt-m14 behind the new chain), and gives rs-cpt-m14 the two links more
# that rs-m14 got (more-links.sh).
cd "$WORK/eullm" || exit 1
grep -q "def partial_checkpoints" forge/scripts/cpt_full.py ||
    { echo "!! git pull first: cpt_full.py does not skip cut-off checkpoints"; exit 1; }
grep -q "RUN_ARGS" forge/scripts/leonardo/plans/2026-12-07-cpt.sh ||
    { echo "!! git pull first: the CPT plan has no RUN_ARGS"; exit 1; }
C=$WORK/eullm_runs/cpt
# the CPT plan starts a run again from step 0 when this marker is missing
for n in r2l-k10 m14-k10; do
    [ -e "$C/$n/frozen-v2" ] || { echo "!! $C/$n/frozen-v2 missing: the CPT plan would remove its checkpoints; stopped"; exit 1; }
done
# and sends the smoke test again, with the chain behind it, without this one
[ -e "$C/smoke2-r2l/DONE" ] || { echo "!! $C/smoke2-r2l/DONE missing: the CPT plan would run the smoke test first; stopped"; exit 1; }
ok=""
for d in "$C"/m14-k10/ckpt/checkpoint-*; do
    [ -d "$d" ] || continue
    if [ -f "$d/trainer_state.json" ]; then
        echo "complete:  $(basename "$d")"; ok=$d
    else
        echo "cut off:   $(basename "$d") (set aside by the next link)"
    fi
done
[ -n "$ok" ] || { echo "!! no complete checkpoint in $C/m14-k10/ckpt: send this output"; exit 1; }

bash forge/scripts/leonardo/plans/2026-12-07-cpt.sh || exit 1
bash forge/scripts/leonardo/plans/2026-12-09-rsft.sh || exit 1
bash forge/scripts/leonardo/plans/2026-12-09-more-links.sh rs-cpt-m14 2
echo "the 14B now:"
squeue --me -h -o "%j %b %T" | grep -E "m14" | sed "s/-[0-9]* / /" | sort | uniq -c
