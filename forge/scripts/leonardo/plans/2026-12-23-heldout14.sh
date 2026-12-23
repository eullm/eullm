#!/bin/bash
# 23 December 2026, night: the held-out exams of the CPT 14B after its OPD.
#
#   cd $WORK/eullm && git pull -q && bash forge/scripts/leonardo/plans/2026-12-23-heldout14.sh
#
# The 14B's recipe is settled on the development sets (experiments log,
# section 45): CPT, then 200 steps of OPD toward r2l. Both fixes tried on it
# (the absent-article prompts, a GRPO round before the OPD) cost the
# practical exam, and a GRPO round after the OPD teaches nothing. Against the
# 8B candidate (r2l-k850-g1-opd200) no difference is shown on any development
# exam, for either seed, and on the practical exam with one duration changed
# no model gives the remembered duration. What is left to measure is the
# held-out exams, on articles no training row was written from: the 8B
# candidate was ahead of r2l there on statutes (15:5 with the note) and behind
# on the practical held-out (41 of 70 against 48).
#
# Both seeds sit them: two seeds of one recipe, reported as the recipe's
# numbers, not one seed chosen on the held-out. Per seed, the statute exam
# with the note and without it and the practical held-out, one GPU each (two
# hours for a 14B), each behind it its own judge (rubric v3, quiet).
# Totals only: compare_graded.py on these answers prints counts, never items.
# Idempotent: run again, it queues only what is missing.
cd "$WORK/eullm" || exit 1
source forge/scripts/leonardo/lanes.sh && type heldout_exam >/dev/null && echo "lanes ok" || exit 1

T14=$WORK/eullm_runs/cpt/m14-k10/merged
[ -e "$T14/config.json" ] || { echo "!! no CPT 14B at $T14 (the 14B's tokenizer)"; exit 1; }
ls "$WORK"/norms/legislazione_*.chunks.jsonl >/dev/null 2>&1 || { echo "!! no legislation in $WORK/norms"; exit 1; }
for f in "$HX" "$PHX"; do [ -s "$f" ] || { echo "!! no held-out exam at $f"; exit 1; }; done
echo "held-out: $(grep -c . "$HX") statute questions, $(grep -c . "$PHX") practical"

for n in cpt-m14-k10-opd200 cpt-m14-k10-opd200s1; do heldout_exam "$n" "$T14" || exit 1; done

sleep 5; squeue --me -h -o "%j %T" | grep -E "heldout|judge" | sort | uniq -c
