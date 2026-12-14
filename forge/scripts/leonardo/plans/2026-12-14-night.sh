#!/bin/bash
# The night of 14-15 December 2026: the candidate's recipe on the CPT 8B.
#
#   cd $WORK/eullm && git pull -q && bash forge/scripts/leonardo/plans/2026-12-14-night.sh
#
# The candidate (r2l-k850-g1-opd200) is a knowledge LoRA on r2l, one GRPO
# round of 750 steps with the judge as reward, then OPD toward r2l for 200
# steps (plans/2026-12-07-c3.sh). The CPT 8B (cpt-r2l-k10) knows the
# statutes far better (probe 74 against 50) and refuses with the texts in
# hand (devbig 132); the OPD alone brought it level with the candidate but
# for the absent articles, where it abstains and then quotes text [1]
# (experiments log, section 41). This lane runs the candidate's recipe
# unchanged from the CPT 8B in place of the knowledge LoRA: the GRPO round
# rewards with the same judge that failed those answers, and with programs
# that check deadlines and abstentions; then the OPD, seeds 0 and 1, with
# its original prompts. Beside plans/2026-12-14-nx.sh, the other way to the
# same fix (the OPD alone, with absent-article prompts).
#
# Three GPUs a link for the GRPO (five links of two hours), two for the
# OPD; each step waits for the one before, the probe for the two OPDs.
# A day's work at least: it carries on after the user has gone.
# Idempotent: run again, it queues only what is missing.
cd "$WORK/eullm" || exit 1
source forge/scripts/leonardo/lanes.sh && type grpo opd probe >/dev/null && echo "lanes ok" || exit 1
sinfo -p lrd_all_serial -h -o %t 2>/dev/null | grep -qE "^(idle|mix|alloc)-?$" || export SERIAL_LIMIT=0

CS=$WORK/eullm_runs/cpt/r2l-k10/merged
P7=$G/prompts-r2q-steps-8b-p7.jsonl
[ -e "$CS/config.json" ] || { echo "!! no CPT 8B at $CS"; exit 1; }
[ -s "$P7" ] || { echo "!! no GRPO prompts at $P7"; exit 1; }
[ -e "$R/config.json" ] || { echo "!! no OPD teacher at $R"; exit 1; }
N=cpt-r2l-k10-g1

p=$(grpo "$N" "$CS" 5 "$P7" "") || exit 1
echo "$N: GRPO round, packaging ${p:-done}"
[ -e "$G/$N/merged/config.json" ] && p=""
for n in "$N-opd200|--steps 200" "$N-opd200s1|--steps 200 --seed 1"; do
    IFS="|" read -r m args <<< "$n"
    echo "$m: packaging $(OPD_LINKS=2 opd "$m" "$G/$N/merged" "$R" "$args" "$p")"
done
probe eullm-knowledge-probe-cpt-g1 cpt-k10-g1-opd200s1 \
    cpt-k10-g1=$N cpt-k10-g1-opd200=$N-opd200 cpt-k10-g1-opd200s1=$N-opd200s1

sleep 5; squeue --me -h -o "%j" | sed "s/-[0-9]*$//" | grep -E "cpt-r2l-k10-g1|probe-cpt-g1" | sort | uniq -c
